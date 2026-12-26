"""E19 (continuum in t_c): prove recovery for EVERY clearing time in [0, T], not just at grid points.

cct19.py proves single clearing times. Here the clearing time is a set: for a window [t_a, t_a + d] the post-fault
initial set is Omega = { phi_fault(s; y) : s in [0, d], y in X(t_a) } and it is enclosed as a thin parallelotope:
  no straddling droop on the fault-on a priori box [Y] over [0, d] (nominal field = true field there):
      phi(s; y) in xh + s a1 + s^2 a2 + s^3 x_3([Y]) + (I + [0,d] J([Y]) [V]) (y - xh) + (rad of a1, a2 terms)
      with a1 = mid x_1(xh), a2 = mid x_2(xh); (s, s^2) are treated as independent parameters in [0,d] x [0,d^2];
  straddling droop (kink inside [Y]): first order only,  phi(s; y) in y + s c + [0,d] (f_incl([Y]) - c), c = f(xh).
The set is written as xh + Q r with Q from QR of [a1, a2, I] (so the long direction of Omega is one coordinate of r)
and handed to the same post-fault proof as cct19 (enclosure must enter S_P). A failed window is split in two, down to
d = 2^-14 s. [0, t_in] is covered when every fault-on a priori box [Y] up to t_in lies inside S_P.
Output results/e19/cover/bus_XX.json: covered_to_s = the largest T with every t_c in [0, T] proved.
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ivm import IV, matmul, up
from integ import Lohner, hull0h, qinv
from drive import advance
import cct19

COVDIR = os.path.join(ROOT, "results", "e19", "cover")
D_START = 2.0 ** -7; D_MIN = 2.0 ** -14


def window_set(B, st, d):
    """Enclosure of {phi_fault(s; y): s in [0, d], y in st} as a doubleton (xh, Q, r)."""
    lo = B.lof; md = B.mf; N = lo.N
    xh, Bm, r = st
    X0 = lo.box(st)
    Y = lo.apriori(X0, d)
    if Y is None: return None, "picard"
    cls, umid, urad = md.classify(Y)
    dI = IV.hull(0.0, d)                     # s in [0, d]
    if not (cls == 2).any():
        tm, tr = md.taylor(IV(np.stack([Y.m, xh]), np.stack([Y.r, np.zeros(N)])), cls, umid, 3)
        J = IV(tm[1, 0, :, 1:], tr[1, 0, :, 1:]); V = lo.vbound(J, d)
        if V is None: return None, "picardV"
        a1 = IV(tm[1, 1, :, 0], tr[1, 1, :, 0]); a2 = IV(tm[2, 1, :, 0], tr[2, 1, :, 0])
        x3 = IV(tm[3, 0, :, 0], tr[3, 0, :, 0])
        Dm = IV(np.eye(N)) + hull0h(matmul(J, V), d)
        cols = [a1.m, a2.m]
        d2 = IV.hull(0.0, d * d * (1 + 2.0 ** -50)); d3 = IV.hull(0.0, d ** 3 * (1 + 2.0 ** -48))
        E = IV(np.zeros(N), a1.r) * dI + IV(np.zeros(N), a2.r) * d2 + x3 * d3 + matmul(matmul(Dm, Bm), r)
        terms = [(a1.m, dI), (a2.m, d2)]
    else:
        c = md.f_incl(IV(xh)).m
        E = matmul(Bm, r) + hull0h(md.f_incl(Y) - c, d)
        terms = [(c, dI)]; cols = [c]
    A = np.column_stack(cols + [np.eye(N)])
    Q, _ = np.linalg.qr(A); Q = Q[:, :N]
    Qi = qinv(Q)
    rn = matmul(Qi, E)
    for v, s in terms:
        rn = rn + matmul(Qi, IV(v)) * s
    return (xh.copy(), Q, rn), None


def cover_bus(bus, t_target):
    fn = os.path.join(COVDIR, f"bus_{bus:02d}.json")
    if os.path.exists(fn): return json.load(open(fn))
    t0 = time.time(); B = cct19.Bus(bus)
    # (1) [0, t_in]: every fault-on a priori box inside S
    t_in = 0.0; st = B.grid[0]; k = 0
    while t_in < t_target:
        log = []
        new, why = advance(B.lof, st, cct19.HF, max_depth=22, log=log)
        if new is None: break
        ok = True
        for (h, Y, info) in log:
            sY = (Y.m.copy(), np.eye(len(Y.m)), IV(np.zeros(len(Y.m)), Y.r))
            if min(B.vs(sY)) >= 1: ok = False; break
        if not ok: break
        st = new; t_in += cct19.HF; k += 1
    windows = []; covered = t_in

    def prove(ta, sta, d, depth):
        nonlocal covered
        if ta + d > t_target + 1e-12: d = t_target - ta
        S, why = window_set(B, sta, d)
        r = B.post(S) if S is not None else dict(proved=False, reason=why)
        windows.append(dict(t_a=ta, d=d, proved=r["proved"], reason=r.get("reason"), t_enter=r.get("t_enter"),
                            max_width=r.get("max_width")))
        print(bus, json.dumps(windows[-1]), flush=True)
        if r["proved"]:
            covered = ta + d; return True
        if d / 2 < D_MIN: return False
        if not prove(ta, sta, d / 2, depth + 1): return False
        stm, why = advance(B.lof, sta, d / 2, max_depth=22)
        if stm is None: return False
        return prove(ta + d / 2, stm, d / 2, depth + 1)

    ta = t_in; sta = st
    while ta < t_target - 1e-12:
        d = min(D_START, t_target - ta)
        if not prove(ta, sta, d, 0): break
        sta, why = advance(B.lof, sta, d, max_depth=22)
        if sta is None: break
        ta += d
    out = dict(bus=bus, t_target=t_target, t_in_fault_boxes_in_S=t_in, covered_to_s=covered,
               n_windows=len(windows), windows=windows, seconds=round(time.time() - t0, 1))
    os.makedirs(COVDIR, exist_ok=True); json.dump(out, open(fn, "w"), indent=1)
    return out


if __name__ == "__main__":
    buses = [int(b) for b in sys.argv[1].split(",")]
    tg = {}
    for b in buses:
        o = json.load(open(os.path.join(cct19.BUSDIR, f"bus_{b:02d}.json")))
        tg[b] = o["proved_cct_s"]
    procs = int(os.environ.get("E19_PROCS", "1"))
    jobs = [(b, tg[b]) for b in buses]
    if procs > 1:
        from multiprocessing import Pool
        with Pool(procs) as pool: pool.starmap(cover_bus, jobs, chunksize=1)
    else:
        for j in jobs: cover_bus(*j)
