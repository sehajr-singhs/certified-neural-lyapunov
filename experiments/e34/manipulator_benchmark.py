"""UC3b E34: sector-cone synthesis and box branch-and-bound on a 6-DOF arm.

The benchmark is a normalized rigid-chain Lagrangian model.  Its mass matrix is
constant diagonal, which is a valid special case of M(q).  Gravity is the
gradient of a potential containing sin(q_i), cos(q_i)-1, and sin(q_i-q_j)
terms.  The controller is torque saturated componentwise.

The Q-form program synthesizes Y=KQ.  The saturation is represented by
w=sat(Kx)-Kx with sector [-1,0].  The trigonometric channels use scalar
sectors computed from the declared position box.  The interval check uses
mpmath interval arithmetic at 50 decimal digits.

The baseline is an explicit interval box branch-and-bound on the same
nonlinear decrease inequality.  It is intentionally not called a CROWN result:
the target is an analytic plant inequality rather than a neural network.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from pathlib import Path

import cvxpy as cp
import mpmath as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "e34"
OUT.mkdir(parents=True, exist_ok=True)

NQ_FULL = 6
TORQUE_MAX = 2.5
BETA = 0.08
MASS = np.array([1.00, 1.08, 1.16, 1.24, 1.32, 1.40], dtype=float)
DAMPING = np.array([0.42, 0.45, 0.48, 0.51, 0.54, 0.57], dtype=float)
GRAVITY = np.array([1.10, 1.00, 0.92, 0.84, 0.78, 0.72], dtype=float)
COS_GRAVITY = np.array([0.08, 0.07, 0.06, 0.05, 0.045, 0.04], dtype=float)
COUPLING = np.array([0.11, 0.105, 0.10, 0.095, 0.09], dtype=float)


def model_description() -> dict:
    return {
        "name": "normalized_rigid_chain_6dof",
        "state": "x=[q_1,...,q_6,qd_1,...,qd_6]",
        "state_dim": 12,
        "dof": 6,
        "mass_matrix": "M(q)=diag(m_i), a constant diagonal special case of M(q)",
        "coriolis_matrix": "C(q,qd)=diag(d_i), viscous C qd",
        "gravity": "g_i=a_i sin(q_i)+c_i(cos(q_i)-1)+sum_j b_ij sin(q_i-q_j)",
        "torque": "tau_i=clip((Kx)_i,-2.5,2.5)",
        "equilibrium": "q=0, qd=0, tau=0",
        "sector_channels": [
            "sin(q_i)",
            "cos(q_i)-1",
            "sin(q_i-q_(i+1))",
            "sat(Kx)-Kx",
        ],
    }


def plant_matrices(nq: int, q_half: float):
    """Return A0, B, C, alpha, beta and channel metadata for nq joints."""
    d = 2 * nq
    inv_m = 1.0 / MASS[:nq]
    A0 = np.zeros((d, d), dtype=float)
    A0[:nq, nq:] = np.eye(nq)
    A0[nq:, nq:] = -np.diag(inv_m * DAMPING[:nq])
    G = np.zeros((d, nq), dtype=float)
    G[nq:, :] = np.diag(inv_m)

    columns = []
    rows = []
    alpha = []
    beta = []
    labels = []

    for i in range(nq):
        col = np.zeros(d)
        col[nq + i] = -inv_m[i] * GRAVITY[i]
        row = np.zeros(d)
        row[i] = 1.0
        columns.append(col)
        rows.append(row)
        alpha.append(math.cos(q_half))
        beta.append(1.0)
        labels.append(f"sin_q_{i + 1}")

    for i in range(nq):
        col = np.zeros(d)
        col[nq + i] = -inv_m[i] * COS_GRAVITY[i]
        row = np.zeros(d)
        row[i] = 1.0
        columns.append(col)
        rows.append(row)
        alpha.append(-0.5 * q_half)
        beta.append(0.5 * q_half)
        labels.append(f"cos_q_{i + 1}_minus_1")

    for i in range(nq - 1):
        col = np.zeros(d)
        col[nq + i] = -inv_m[i] * COUPLING[i]
        col[nq + i + 1] = inv_m[i + 1] * COUPLING[i]
        row = np.zeros(d)
        row[i] = 1.0
        row[i + 1] = -1.0
        columns.append(col)
        rows.append(row)
        alpha.append(math.cos(2.0 * q_half))
        beta.append(1.0)
        labels.append(f"sin_q_{i + 1}_minus_q_{i + 2}")

    Bp = np.column_stack(columns) if columns else np.zeros((d, 0))
    Cp = np.row_stack(rows) if rows else np.zeros((0, d))
    return A0, G, Bp, Cp, np.array(alpha), np.array(beta), labels


def lmi_numeric(Q, T, Y, A0, G, Bp, Cp, alpha, beta):
    """Build the Q-form LMI matrix for a solved float point."""
    d = Q.shape[0]
    mt = len(alpha)
    kappa = beta - alpha
    Alinear = A0 + Bp @ np.diag(alpha) @ Cp
    top = Alinear @ Q + Q @ Alinear.T
    bottom = Bp @ np.diag(T[:mt]) + Q @ Cp.T @ np.diag(kappa)
    t_sat = T[mt:]
    cross_sat = G @ np.diag(t_sat) + Y.T
    cross = np.column_stack([bottom, cross_sat])
    lower = -2.0 * np.diag(T)
    return np.block([[top, cross], [cross.T, lower]])


def solve_lmi(nq: int, q_half: float, v_half: float):
    started = time.perf_counter()
    d = 2 * nq
    A0, G, Bp, Cp, alpha, beta, labels = plant_matrices(nq, q_half)
    mt = len(alpha)
    m = mt + nq
    Q = cp.Variable((d, d), symmetric=True)
    T = cp.Variable(m)
    Y = cp.Variable((nq, d))
    kappa = beta - alpha
    Alinear_Q = A0 @ Q + Bp @ np.diag(alpha) @ Cp @ Q
    top = Alinear_Q + Alinear_Q.T
    cross_plant = Bp @ cp.diag(T[:mt]) + Q @ Cp.T @ np.diag(kappa)
    cross_sat = G @ cp.diag(T[mt:]) + Y.T
    cross = cp.hstack([cross_plant, cross_sat])
    lmi = cp.bmat([[top, cross], [cross.T, -2.0 * cp.diag(T)]])
    h = np.r_[np.full(nq, q_half), np.full(nq, v_half)]
    constraints = [
        Q >> 1e-5 * np.eye(d),
        T >= 1e-5,
        T <= 100.0,
        cp.diag(Q) <= (h * h) * (1.0 - 1e-7),
        lmi << -1e-5 * np.eye(d + m),
    ]
    problem = cp.Problem(cp.Maximize(cp.log_det(Q)), constraints)
    try:
        problem.solve(solver=cp.CLARABEL, verbose=False, max_iter=250)
    except Exception as exc:
        return {"status": "error", "error": repr(exc), "wall_time_s": time.perf_counter() - started}
    elapsed = time.perf_counter() - started
    if Q.value is None or T.value is None or Y.value is None:
        return {
            "status": str(problem.status),
            "wall_time_s": elapsed,
            "channels": m,
            "lmi_matrix_dim": d + m,
        }
    Qv = 0.5 * (np.asarray(Q.value, float) + np.asarray(Q.value, float).T)
    Tv = np.asarray(T.value, float).reshape(-1)
    Yv = np.asarray(Y.value, float)
    try:
        K = Yv @ np.linalg.inv(Qv)
    except np.linalg.LinAlgError:
        K = np.full((nq, d), np.nan)
    M = lmi_numeric(Qv, Tv, Yv, A0, G, Bp, Cp, alpha, beta)
    interval = interval_check(Qv, M, h)
    logdet = float(np.linalg.slogdet(Qv)[1])
    extent = np.sqrt(np.maximum(np.diag(Qv), 0.0))
    return {
        "status": str(problem.status),
        "wall_time_s": elapsed,
        "state_dim": d,
        "joints": nq,
        "channels": m,
        "trig_channels": mt,
        "lmi_variables": int(d * (d + 1) // 2 + m + nq * d),
        "lmi_matrix_dim": d + m,
        "q_half": q_half,
        "v_half": v_half,
        "logdet_Q": logdet,
        "Q": Qv.tolist(),
        "T": Tv.tolist(),
        "Y": Yv.tolist(),
        "K": K.tolist(),
        "extent": extent.tolist(),
        "certified_region": {
            "coordinate_half_width": extent.tolist(),
            "position_half_width_min": float(np.min(extent[:nq])),
            "position_half_width_max": float(np.max(extent[:nq])),
            "velocity_half_width_min": float(np.min(extent[nq:])),
            "velocity_half_width_max": float(np.max(extent[nq:])),
            "ellipsoid_volume": ellipsoid_volume(Qv),
        },
        "interval": interval,
        "sector_labels": labels + [f"sat_residual_{i + 1}" for i in range(nq)],
    }


def mp_interval(value: float):
    v = mp.mpf(float(value))
    return mp.iv.mpf([v, v])


def iv_lower(value) -> float:
    return float(value.a)


def iv_upper(value) -> float:
    return float(value.b)


def interval_cholesky(matrix):
    n = len(matrix)
    lower = [[None] * n for _ in range(n)]
    min_pivot = math.inf
    for j in range(n):
        s = matrix[j][j]
        for k in range(j):
            s -= lower[j][k] * lower[j][k]
        lo = iv_lower(s)
        min_pivot = min(min_pivot, lo)
        if lo <= 0.0:
            return False, j, min_pivot
        lower[j][j] = mp.iv.sqrt(s)
        for i in range(j + 1, n):
            s2 = matrix[i][j]
            for k in range(j):
                s2 -= lower[i][k] * lower[j][k]
            lower[i][j] = s2 / lower[j][j]
    return True, n, min_pivot


def interval_check(Q: np.ndarray, lmi: np.ndarray, h: np.ndarray) -> dict:
    mp.iv.dps = 50
    q_iv = [[mp_interval(Q[i, j]) for j in range(Q.shape[1])] for i in range(Q.shape[0])]
    neg_lmi = [[mp_interval(-lmi[i, j]) for j in range(lmi.shape[1])] for i in range(lmi.shape[0])]
    q_ok, q_pivots, q_min = interval_cholesky(q_iv)
    lmi_ok, lmi_pivots, lmi_min = interval_cholesky(neg_lmi)
    box_ok = True
    box_margin = math.inf
    for i in range(len(h)):
        margin = mp_interval(float(h[i] * h[i] - Q[i, i]))
        box_margin = min(box_margin, iv_lower(margin))
        box_ok = box_ok and iv_lower(margin) > 0.0
    return {
        "precision_digits": 50,
        "passed": bool(q_ok and lmi_ok and box_ok),
        "lmi_passed": bool(lmi_ok),
        "q_passed": bool(q_ok),
        "box_passed": bool(box_ok),
        "lmi_pivots": int(lmi_pivots),
        "q_pivots": int(q_pivots),
        "pivots": int(lmi_pivots + q_pivots),
        "lmi_min_pivot_lower": float(lmi_min),
        "q_min_pivot_lower": float(q_min),
        "box_min_margin_lower": float(box_margin),
    }


def ellipsoid_volume(Q: np.ndarray) -> float:
    sign, logdet = np.linalg.slogdet(Q)
    if sign <= 0:
        return 0.0
    d = Q.shape[0]
    return float(math.pi ** (d / 2.0) / math.gamma(d / 2.0 + 1.0) * math.exp(0.5 * logdet))


def gravity_interval(qs):
    nq = len(qs)
    out = [iv_const(0.0) for _ in range(nq)]
    for i in range(nq):
        out[i] = out[i] + iv_sin(qs[i]) * GRAVITY[i]
        out[i] = out[i] + (iv_cos(qs[i]) - iv_const(1.0)) * COS_GRAVITY[i]
    for i in range(nq - 1):
        coupling = iv_sin(qs[i] - qs[i + 1]) * COUPLING[i]
        out[i] = out[i] + coupling
        out[i + 1] = out[i + 1] - coupling
    return out


class FInterval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        if hi is None:
            hi = lo
        self.lo = float(min(lo, hi))
        self.hi = float(max(lo, hi))

    def __add__(self, other):
        other = as_interval(other)
        return FInterval(math.nextafter(self.lo + other.lo, -math.inf), math.nextafter(self.hi + other.hi, math.inf))

    __radd__ = __add__

    def __neg__(self):
        return FInterval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-as_interval(other))

    def __rsub__(self, other):
        return as_interval(other) - self

    def __mul__(self, other):
        other = as_interval(other)
        vals = [self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi]
        return FInterval(math.nextafter(min(vals), -math.inf), math.nextafter(max(vals), math.inf))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = as_interval(other)
        if other.lo <= 0.0 <= other.hi:
            return FInterval(-math.inf, math.inf)
        return self * FInterval(1.0 / other.hi, 1.0 / other.lo)


def as_interval(value):
    return value if isinstance(value, FInterval) else FInterval(value)


def iv_const(value):
    return FInterval(value)


def iv_sin(value):
    value = as_interval(value)
    points = [value.lo, value.hi]
    step = math.pi / 2.0
    start = math.ceil(value.lo / step)
    stop = math.floor(value.hi / step)
    points.extend(k * step for k in range(start, stop + 1))
    vals = [math.sin(x) for x in points]
    return FInterval(math.nextafter(min(vals), -math.inf), math.nextafter(max(vals), math.inf))


def iv_cos(value):
    value = as_interval(value)
    points = [value.lo, value.hi]
    step = math.pi
    start = math.ceil(value.lo / step)
    stop = math.floor(value.hi / step)
    points.extend(k * step for k in range(start, stop + 1))
    vals = [math.cos(x) for x in points]
    return FInterval(math.nextafter(min(vals), -math.inf), math.nextafter(max(vals), math.inf))


def iv_clip(value, limit):
    value = as_interval(value)
    return FInterval(max(-limit, value.lo), min(limit, value.hi))


def exact_dynamics_interval(box, P, K, beta=BETA):
    """Interval upper bound for dV/dt+beta V on a state box."""
    d = len(box)
    nq = d // 2
    xs = [FInterval(lo, hi) for lo, hi in box]
    qs = xs[:nq]
    vs = xs[nq:]
    g = gravity_interval(qs)
    z = []
    for i in range(nq):
        total = iv_const(0.0)
        for j in range(d):
            total = total + xs[j] * K[i, j]
        z.append(total)
    tau = [iv_clip(v, TORQUE_MAX) for v in z]
    f = vs + [(tau[i] - DAMPING[i] * vs[i] - g[i]) / MASS[i] for i in range(nq)]
    grad = []
    for i in range(d):
        total = iv_const(0.0)
        for j in range(d):
            total = total + xs[j] * (2.0 * P[i, j])
        grad.append(total)
    dv = iv_const(0.0)
    vv = iv_const(0.0)
    for i in range(d):
        dv = dv + grad[i] * f[i]
        for j in range(d):
            vv = vv + xs[i] * P[i, j] * xs[j]
    result = dv + beta * vv
    return result


def branch_and_bound(P: np.ndarray, K: np.ndarray, extents: np.ndarray, timeout_s: float = 5.0) -> dict:
    started = time.perf_counter()
    d = len(extents)
    queue = deque()
    queue.append([(-float(v), float(v)) for v in extents])
    proved = 0
    split = 0
    violation = None
    max_upper = -math.inf
    max_queue = 1
    while queue:
        if time.perf_counter() - started >= timeout_s:
            break
        box = queue.popleft()
        upper = exact_dynamics_interval(box, P, K).hi
        lower = exact_dynamics_interval(box, P, K).lo
        max_upper = max(max_upper, upper)
        if upper <= 0.0:
            proved += 1
            continue
        if lower > 0.0:
            violation = {"lower_bound": lower, "upper_bound": upper, "box": box}
            break
        widths = [hi - lo for lo, hi in box]
        idx = int(np.argmax(widths))
        lo, hi = box[idx]
        mid = 0.5 * (lo + hi)
        left = list(box)
        right = list(box)
        left[idx] = (lo, mid)
        right[idx] = (mid, hi)
        queue.append(left)
        queue.append(right)
        split += 1
        max_queue = max(max_queue, len(queue))
    elapsed = time.perf_counter() - started
    timed_out = bool(queue) and violation is None and elapsed >= timeout_s
    return {
        "method": "analytic_interval_box_branch_and_bound",
        "auto_lirpa_available": False,
        "timeout_cap_s": timeout_s,
        "runtime_s": elapsed,
        "timed_out": timed_out,
        "completed": not queue and violation is None,
        "nodes_proved": proved,
        "nodes_split": split,
        "nodes_pending": len(queue),
        "max_queue": max_queue,
        "max_interval_upper_bound": max_upper,
        "violation": violation,
    }


def adaptive_run(nq: int):
    q_half = 0.18
    v_half = 0.30
    accepted = []
    attempts = []
    current = None
    for step in range(4):
        result = solve_lmi(nq, q_half, v_half)
        record = {
            "step": step,
            "q_half": q_half,
            "v_half": v_half,
            "status": result.get("status"),
            "wall_time_s": result.get("wall_time_s"),
            "interval_passed": result.get("interval", {}).get("passed", False),
            "logdet_Q": result.get("logdet_Q"),
        }
        if result.get("status") in ("optimal", "optimal_inaccurate") and result.get("interval", {}).get("passed", False):
            if current is None or result["logdet_Q"] > current["logdet_Q"] + 1e-6:
                current = result
                accepted.append(record | {"accepted": True})
            else:
                attempts.append(record | {"accepted": False})
        else:
            attempts.append(record | {"accepted": False})
        if step == 3:
            break
        q_half *= 1.18
        v_half *= 1.12
    if current is None:
        raise RuntimeError(f"No interval-certified LMI for nq={nq}: {attempts}")
    current["adaptive"] = {"accepted": accepted, "attempts": attempts, "steps": len(accepted) + len(attempts)}
    return current


def main():
    started = time.perf_counter()
    dimensions = [4, 6, 8, 10, 12]
    rows = []
    for d in dimensions:
        nq = d // 2
        result = adaptive_run(nq)
        P = np.linalg.inv(np.asarray(result["Q"], float))
        K = np.asarray(result["K"], float)
        bnb = branch_and_bound(P, K, np.asarray(result["extent"], float), timeout_s=5.0)
        result["interval"]["time_s"] = result["wall_time_s"]
        result["bnb"] = bnb
        result["model_dimension"] = d
        result["exact_model"] = model_description()
        result["exact_model"]["state_dim"] = d
        rows.append(result)
        output = OUT / f"manipulator_d{d}.json"
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({
            "d": d,
            "status": result["status"],
            "lmi_variables": result["lmi_variables"],
            "pivots": result["interval"]["pivots"],
            "interval_passed": result["interval"]["passed"],
            "synthesis_s": round(result["wall_time_s"], 3),
            "bnb_s": round(bnb["runtime_s"], 3),
            "bnb_timeout": bnb["timed_out"],
        }), flush=True)
    summary = {
        "experiment": "E34",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model_description(),
        "beta": BETA,
        "torque_max": TORQUE_MAX,
        "dimensions": dimensions,
        "rows": [
            {
                "state_dim": row["model_dimension"],
                "lmi_variables": row["lmi_variables"],
                "lmi_matrix_dim": row["lmi_matrix_dim"],
                "channels": row["channels"],
                "synthesis_wall_time_s": row["wall_time_s"],
                "interval_time_s": row["interval"]["time_s"],
                "interval_pivots": row["interval"]["pivots"],
                "interval_passed": row["interval"]["passed"],
                "position_half_width_min": row["certified_region"]["position_half_width_min"],
                "position_half_width_max": row["certified_region"]["position_half_width_max"],
                "velocity_half_width_min": row["certified_region"]["velocity_half_width_min"],
                "velocity_half_width_max": row["certified_region"]["velocity_half_width_max"],
                "ellipsoid_volume": row["certified_region"]["ellipsoid_volume"],
                "bnb_runtime_s": row["bnb"]["runtime_s"],
                "bnb_timeout": row["bnb"]["timed_out"],
                "bnb_completed": row["bnb"]["completed"],
                "bnb_nodes_proved": row["bnb"]["nodes_proved"],
                "bnb_nodes_split": row["bnb"]["nodes_split"],
                "bnb_nodes_pending": row["bnb"]["nodes_pending"],
                "bnb_max_interval_upper_bound": row["bnb"]["max_interval_upper_bound"],
            }
            for row in rows
        ],
        "total_wall_time_s": time.perf_counter() - started,
        "notes": [
            "All values in this file are produced by this script on the local machine.",
            "The BnB baseline is an analytic interval box search, not an auto_LiRPA result.",
            "The full 12-state row is the requested six-DOF manipulator benchmark.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(OUT / 'summary.json'), "total_wall_time_s": summary["total_wall_time_s"]}), flush=True)


if __name__ == "__main__":
    main()
