"""E19 validation of the validated integrator.

(0) libm: numpy sin/cos vs mpmath (50 digits) on 200,000 arguments in [-40, 40]: the max error must be below LIBM_ABS.
(a) known solutions:
    pendulum (2 machines, F12 = F21 = 1, M = 1, no damping): theta'' = -4 pi sin theta, theta(0) = 1, closed form
        theta(t) = 2 asin(k sn(K - sqrt(4 pi) t, k^2)), k = sin(1/2), evaluated with mpmath at 40 digits; 10 s.
    droop kink (2 decoupled machines, F = G = 0, Pm = 0, M = 1, c = 10, umax = 1): w1(0) = 0.3 starts saturated and
        crosses the kink at t = 0.2 exactly; w2(0) = -0.05 stays linear. Closed form piecewise; 2 s.
    Every enclosure at every step end must contain the exact solution.
(b) NE39 bus faults: fault-on to t_c then post-fault for 1.5 s; the enclosure at every step end must contain a
    DOP853 reference (rtol 1e-13, atol 1e-14, max_step 1e-3). The reference is not exact, so the report gives both the
    containment flag and the worst distance outside the enclosure in units of the reference's own error scale.
(c) widths over time for those runs.
Writes results/e19/validation.json.
"""
import json, os, sys, time
import numpy as np
import mpmath as mp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ivm import IV, matmul, LIBM_ABS
from integ import Model, Lohner
from drive import point_state, advance, ne39

OUT = os.path.join(ROOT, "results", "e19"); os.makedirs(OUT, exist_ok=True)


def box(st):
    xh, B, r = st
    b = IV(xh) + matmul(B, r)
    return b.lo(), b.hi()


def libm_check(npts=200000):
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.uniform(-40, 40, npts - 2000), rng.uniform(-1e-3, 1e-3, 1000), rng.uniform(-4, 4, 1000)])
    mp.mp.dps = 50
    es = ec = 0.0
    for v in x:
        mv = mp.mpf(float(v))
        es = max(es, abs(float(mp.sin(mv) - mp.mpf(float(np.sin(v))))))
        ec = max(ec, abs(float(mp.cos(mv) - mp.mpf(float(np.cos(v))))))
    return dict(n=int(len(x)), max_abs_err_sin=es, max_abs_err_cos=ec, assumed_bound=LIBM_ABS, ok=bool(max(es, ec) < LIBM_ABS))


def run_known(md, x0, exact, T, H, p=8):
    lo = Lohner(md, p=p); st = point_state(x0); t = 0.0; worst_out = 0.0; ok = True; widths = []
    nsteps = int(round(T / H))
    for i in range(nsteps):
        log = []
        st, why = advance(lo, st, H, log=log)
        if st is None: return dict(ok=False, failed_at=t, reason=str(why))
        t = (i + 1) * H
        lo_, hi_ = box(st); ex = exact(t)
        # exact values (mpmath) compared against the float bounds in mp
        for j in range(len(ex)):
            if not (mp.mpf(float(lo_[j])) <= ex[j] <= mp.mpf(float(hi_[j]))):
                ok = False
                worst_out = max(worst_out, float(max(mp.mpf(float(lo_[j])) - ex[j], ex[j] - mp.mpf(float(hi_[j])))))
        widths.append((round(t, 6), float((hi_ - lo_).max())))
    return dict(ok=ok, contained_all_steps=ok, worst_outside=worst_out, steps=nsteps, H=H, p=p,
                width_at=[w for w in widths if abs(w[0] * 4 - round(w[0] * 4)) < 1e-9], final_width=widths[-1][1])


def pendulum():
    mp.mp.dps = 40
    md = Model([1, 1], [0, 0], [[0, 1], [1, 0]], [[0, 0], [0, 0]], [0, 0], [1, 1])
    k = mp.sin(mp.mpf(1) / 2); m = k ** 2; Ke = mp.ellipk(m); sq = mp.sqrt(4 * mp.pi)
    pi2 = 2 * mp.pi

    def exact(t):
        t = mp.mpf(t); u = Ke - sq * t
        sn, cn, dn = mp.ellipfun('sn', u, m=m), mp.ellipfun('cn', u, m=m), mp.ellipfun('dn', u, m=m)
        th = 2 * mp.asin(k * sn)
        # theta' = 2 k sqrt(K) cn * d(u)/dt ... derived: theta' = -2 k sq cn  (dn cancels with cos(theta/2) = dn)
        thd = -2 * k * sq * cn
        # symmetric split: delta1 = theta/2 + 1/2, delta2 = -theta/2 + 1/2 ... initial delta = (1, 0): mean is 1/2 fixed
        w1 = thd / 2 / pi2
        return [th / 2 + mp.mpf(1) / 2, -th / 2 + mp.mpf(1) / 2, w1, -w1]
    return run_known(md, [1.0, 0.0, 0.0, 0.0], exact, 10.0, 2.0 ** -7)


def droop_kink():
    mp.mp.dps = 40
    md = Model([1, 1], [0, 0], np.zeros((2, 2)), np.zeros((2, 2)), [10, 10], [1, 1])
    pi2 = 2 * mp.pi; t1 = mp.mpf("0.2")

    def exact(t):
        t = mp.mpf(t)
        if t <= t1:
            w1 = mp.mpf(0.3) - t; d1 = pi2 * (mp.mpf(0.3) * t - t * t / 2)
        else:
            w1 = mp.mpf(0.1) * mp.e ** (-10 * (t - t1))
            d1 = pi2 * (mp.mpf(0.3) * t1 - t1 * t1 / 2 + mp.mpf(0.1) * (1 - mp.e ** (-10 * (t - t1))) / 10)
        w2 = mp.mpf(-0.05) * mp.e ** (-10 * t); d2 = pi2 * mp.mpf(-0.05) * (1 - mp.e ** (-10 * t)) / 10
        return [d1, d2, w1, w2]
    # note 0.3 is not exactly representable: the float initial state is used, and the exact solution uses mpf(0.3)
    # (the same float value), so t1 = (0.3_float - 0.1) exactly ... see below
    return md, exact


def droop_run():
    md, _ = droop_kink(); mp.mp.dps = 40
    w0 = mp.mpf(0.3); pi2 = 2 * mp.pi; t1 = w0 - mp.mpf(1) / 10      # kink where 10 w = 1 exactly

    def exact(t):
        t = mp.mpf(t)
        if t <= t1:
            w1 = w0 - t; d1 = pi2 * (w0 * t - t * t / 2)
        else:
            w1 = mp.mpf(1) / 10 * mp.e ** (-10 * (t - t1))
            d1 = pi2 * (w0 * t1 - t1 * t1 / 2 + (1 - mp.e ** (-10 * (t - t1))) / 100)
        w2c = mp.mpf(-0.05)
        w2 = w2c * mp.e ** (-10 * t); d2 = pi2 * w2c * (1 - mp.e ** (-10 * t)) / 10
        return [d1, d2, w1, w2]
    return run_known(md, [0.0, 0.0, 0.3, -0.05], exact, 2.0, 2.0 ** -7)


def ne39_run(bus, m_clear, T_post=1.5, H=2.0 ** -8):
    from scipy.integrate import solve_ivp
    L, CT = ne39(); fo = CT.build({"kind": "bus_fault", "bus": bus})["fault_on"]
    mf = Model(L.M, fo["Pm"], fo["F"], fo["G"], L.coff, L.umax); mp_ = Model(L.M, L.Pm, L.F, L.G, L.coff, L.umax)
    x0 = np.concatenate([L.d0, np.full(L.n, L.om0)]); tc = m_clear * 2.0 ** -10

    def rhs(md):
        def f(t, x):
            n = md.n; d, w = x[:n], x[n:]
            dij = d[:, None] - d[None, :]
            Pe = (md.F * np.sin(dij) + md.G * np.cos(dij)).sum(1)
            return np.concatenate([2 * np.pi * w, (md.Pm - np.clip(md.c * w, -md.umax, md.umax) - Pe) / md.M])
        return f
    kw = dict(method="DOP853", rtol=1e-13, atol=1e-14, max_step=1e-3, dense_output=True)
    s1 = solve_ivp(rhs(mf), (0, tc), x0, **kw)
    s2 = solve_ivp(rhs(mp_), (tc, tc + T_post), s1.y[:, -1], **kw)
    ref = lambda t: s1.sol(t) if t <= tc else s2.sol(t)
    out = dict(bus=bus, t_clear=tc, ok=True, worst_outside=0.0, worst_outside_rel_to_ref_tol=0.0, widths=[])
    st = point_state(x0); t = 0.0; lo = Lohner(mf); t0 = time.time()
    for phase, T, md in (("fault", tc, mf), ("post", tc + T_post, mp_)):
        lo = Lohner(md)
        while t < T - 1e-12:
            h = min(H, T - t)
            st, why = advance(lo, st, h)
            if st is None:
                out.update(ok=False, failed=f"{phase} at t={t}: {why}"); return out
            t = t + h
            a, b = box(st); r = ref(t)
            outside = np.maximum(a - r, r - b).max()
            if outside > 0:
                out["ok"] = False
            out["worst_outside"] = max(out["worst_outside"], float(max(outside, 0)))
            tolref = (1e-13 * np.abs(r) + 1e-14).max()
            out["worst_outside_rel_to_ref_tol"] = max(out["worst_outside_rel_to_ref_tol"], float(max(outside, 0) / tolref))
            if abs(t * 20 - round(t * 20)) < 1e-9 or abs(t - tc) < 1e-12:
                out["widths"].append(dict(t=round(t, 6), phase=phase, max_width=float((b - a).max())))
    out["seconds"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    what = sys.argv[1:] or ["libm", "pendulum", "droop", "ne39"]
    fn = os.path.join(OUT, "validation.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    if "libm" in what: res["libm"] = libm_check(); print("libm", res["libm"], flush=True)
    if "pendulum" in what: res["pendulum"] = pendulum(); print("pendulum", {k: v for k, v in res["pendulum"].items() if k != "width_at"}, flush=True)
    if "droop" in what: res["droop_kink"] = droop_run(); print("droop", {k: v for k, v in res["droop_kink"].items() if k != "width_at"}, flush=True)
    if "ne39" in what:
        res["ne39"] = []
        for bus, m in ((29, 300), (16, 600), (5, 500), (38, 300)):
            r = ne39_run(bus, m); res["ne39"].append(r)
            print("ne39", {k: v for k, v in r.items() if k != "widths"}, flush=True)
            json.dump(res, open(fn, "w"), indent=1)
    json.dump(res, open(fn, "w"), indent=1)
