"""E27 simulator: classical NE39 swing model under u = sat(c w + y - z), y = K e_m + phi(e_m), z' = (y - z) / Tw.

e_m: PMU measurement of e against the PRE-event reference (d_ref, om_ref). Optional PMU model (as E22 cct_wa_delay.py):
sampled at PMU_HZ, delivered DELAY_MS later, held. Optional dropout: the measured entries of the dropped machines
(r_i and w_i; machine 1 only w_1, its angle is the angle reference) are zero. The local droop c w is instantaneous.
RK4 at 1 ms. Tw = 0 means no washout (u = sat(c w + y)).
Stability after clearing: simulate on the post-event system; without washout 20 s and max |e~| < 1e-3 (E16/E22
criterion); with washout 40 s and max |e~| < 1e-2, because the washout leaves a slow mode (about 0.06 /s at Tw = 5 s,
measured: a 600 MW step reaches |e~| = 1e-3 only after about 40 s). Losses of synchronism blow up, so this is not
sensitive to the tolerance. With washout, a case that is still in the slow linear tail at 40 s (max |e~| < 0.05 and the
augmented deviation norm shrank by at least 10% over the last 10 s) also counts as stable: the full-gain K60 with
washout decays at only about 0.03 /s (a 300 MW step at bus 16 is at |e~| = 0.016 at 40 s and 0.0025 at 120 s).
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
import lure_q as L

n, k = L.n, L.k
DT = 1e-3
M0 = L.M.copy(); D_BASE = L.d0.copy(); OM_BASE = float(L.om0)


class Ctrl:
    def __init__(self, K=None, Tw=0.0, delay_ms=0.0, pmu_hz=50.0, phi=None, drop=()):
        self.K = np.zeros((n, k)) if K is None else np.asarray(K, float)
        self.wash = Tw > 0 and np.abs(self.K).max() > 0 or (Tw > 0 and phi is not None)
        self.Tw = Tw; self.phi = phi
        self.delay = int(round(delay_ms * 1e-3 / DT)); self.ps = max(1, int(round(1.0 / pmu_hz / DT)))
        self.HL = self.delay + self.ps + 1 if self.delay > 0 else 0
        self.mask = np.ones(k)
        for j in drop:
            self.mask[n - 1 + j] = 0.0
            if j > 0: self.mask[j - 1] = 0.0

    def y(self, Em):
        y = Em @ self.K.T
        if self.phi is not None: y = y + self.phi(Em)
        return y


def err(X, d_ref, om_ref):
    return np.concatenate([(X[..., 1:n] - X[..., :1]) - (d_ref[1:] - d_ref[0]), X[..., n:] - om_ref], -1)


class Sys:
    def __init__(self, Pm, F, G, kappa=1.0):
        self.Pm, self.F, self.G, self.M = np.asarray(Pm, float), np.asarray(F, float), np.asarray(G, float), M0 * kappa


def _f(X, z, y_hold, c, s, ref):
    d, w = X[:, :n], X[:, n:]; sn, cs = np.sin(d), np.cos(d)
    # sum_j F_ij sin(d_i - d_j) + G_ij (cos(d_i - d_j) - [i = j]) via the angle-difference identities (exact)
    Pe = sn * (cs @ s.F.T) - cs * (sn @ s.F.T) + cs * (cs @ s.G.T) + sn * (sn @ s.G.T) - np.diag(s.G)
    y = c.y(err(X, *ref) * c.mask) if y_hold is None else y_hold
    v = L.coff * w + (y - z if c.wash else y)
    u = np.clip(v, -L.umax, L.umax)
    dz = (y - z) / c.Tw if c.wash else np.zeros_like(z)
    return np.concatenate([2 * np.pi * w, (s.Pm - u - Pe) / s.M], 1), dz


def _rk4(X, z, y_hold, c, s, ref):
    a1, b1 = _f(X, z, y_hold, c, s, ref); a2, b2 = _f(X + DT / 2 * a1, z + DT / 2 * b1, y_hold, c, s, ref)
    a3, b3 = _f(X + DT / 2 * a2, z + DT / 2 * b2, y_hold, c, s, ref); a4, b4 = _f(X + DT * a3, z + DT * b3, y_hold, c, s, ref)
    return X + DT / 6 * (a1 + 2 * a2 + 2 * a3 + a4), z + DT / 6 * (b1 + 2 * b2 + 2 * b3 + b4)


class State:
    """Batch of (X, z, measured-e history ring, global step)."""
    def __init__(self, X, z, c, ref, H=None, kstep=None):
        self.X, self.z = X.copy(), z.copy(); B = len(X)
        if c.HL:
            self.H = np.repeat((err(X, *ref) * c.mask)[:, None], c.HL, 1) if H is None else H.copy()   # H[:, 0] newest
            self.kstep = np.zeros(B, int) if kstep is None else np.asarray(kstep, int).copy()
        else:
            self.H = None; self.kstep = np.zeros(B, int) if kstep is None else np.asarray(kstep, int).copy()

    def take(self, idx):
        s = State.__new__(State); s.X, s.z = self.X[idx].copy(), self.z[idx].copy()
        s.H = None if self.H is None else self.H[idx].copy(); s.kstep = self.kstep[idx].copy(); return s


def advance(st, c, s, ref, nsteps, keep=False):
    """In place; keep=True returns the list of single-element snapshots (only for batch size 1). The PMU history is
    a ring buffer here (offset o lives at column (p + o) % HL) and is stored newest-first in the State."""
    out = [st.take([0])] if keep else None
    b = np.arange(len(st.X)); p = 0
    for _ in range(nsteps):
        if c.HL:
            j = np.floor((st.kstep - c.delay) / c.ps) * c.ps
            off = np.minimum((st.kstep - j).astype(int), c.HL - 1)
            y_hold = c.y(st.H[b, (p + off) % c.HL])
        else:
            y_hold = None
        st.X, st.z = _rk4(st.X, st.z, y_hold, c, s, ref)
        if not np.isfinite(st.X).all():
            st.X = np.nan_to_num(st.X, nan=1e3, posinf=1e3, neginf=-1e3); st.z = np.nan_to_num(st.z, nan=1e3, posinf=1e3, neginf=-1e3)
        if c.HL:
            p = (p - 1) % c.HL; st.H[:, p] = err(st.X, *ref) * c.mask
        st.kstep = st.kstep + 1
        if keep:
            q = st.take([0])
            if c.HL: q.H = np.roll(q.H, -p, axis=1)
            out.append(q)
    if c.HL and p: st.H = np.roll(st.H, -p, axis=1)
    return out


def aug_dev(X, z, c, ref, eq, K):
    """Augmented deviation (e~, z~) from the post-event equilibrium eq = (delta*, om*): z* = K e*_pre-ref."""
    ed = err(X, eq["delta"], eq["om0"])
    estar = err(np.concatenate([eq["delta"], np.full(n, eq["om0"])])[None], *ref)[0]
    zs = (np.asarray(K) @ estar) if c.wash else np.zeros(n)
    return np.concatenate([ed, z - zs], 1) if c.wash else ed


def stable(st, c, post, ref, eq, horizon=None, tol=None, chunk=500):
    """Washout loops have a slow mode (about 0.06 /s at Tw = 5 s): 40 s horizon, |e~| < 1e-2. Without washout: 20 s, 1e-3.
    Early exits (checked every 0.5 s): a case is unstable once a relative angle deviation exceeds 10 rad (pole slip) or
    the state is non-finite, and stable once max |e~| < tol / 10 (and, with washout, |z~| < tol / 10): both settled."""
    horizon = (40.0 if c.wash else 20.0) if horizon is None else horizon; tol = (1e-2 if c.wash else 1e-3) if tol is None else tol
    # the 10 s look-back point must fall on a chunk boundary
    assert int(10.0 / DT) % chunk == 0 and int(horizon / DT) % chunk == 0
    st = st.take(np.arange(len(st.X))); B = len(st.X); res = np.zeros(B, bool); act = np.arange(B); steps = int(horizon / DT)
    done = 0; n10 = np.full(B, np.inf)
    while done < steps and len(act):
        m = min(chunk, steps - done); sub = st.take(act); advance(sub, c, post, ref, m); done += m
        x = aug_dev(sub.X, sub.z, c, ref, eq, c.K); ed = np.nan_to_num(np.abs(x[:, :k]), nan=99.0)
        bad = (ed[:, :n - 1].max(1) > 10.0) | ~np.isfinite(sub.X).all(1)
        good = np.nan_to_num(np.abs(x), nan=99.0).max(1) < tol / 10
        nrm = np.nan_to_num(np.linalg.norm(x, axis=1), nan=1e9)
        if done == steps - int(10.0 / DT): n10[act] = nrm
        if done >= steps:
            # settled, or (washout) still in the slow linear tail: small and shrinking by >= 10% over the last 10 s
            good = (ed.max(1) < tol) | (c.wash & (ed.max(1) < 0.05) & (nrm < 0.9 * n10[act]))
        res[act[good & ~bad]] = True
        keep = ~(bad | good)
        st.X[act], st.z[act] = sub.X, sub.z
        if st.H is not None: st.H[act] = sub.H
        st.kstep[act] = sub.kstep
        act = act[keep]
    return res


def rebase(st, c, ref_old, ref_new):
    """Reference update (the 'reference-updated' variant): the measured history is re-expressed against ref_new."""
    if st.H is not None:
        X0 = np.concatenate([ref_new[0], np.full(n, ref_new[1])])[None]
        st.H = st.H - (err(X0, *ref_old) * c.mask)[:, None]
    return st


def fault_cct(c, fault_sys, post_sys, ref, eq, TF=1.0, Pcert=None, ref_post=None, keep_traj=False):
    """Simulated CCT (10 ms grid then 1 ms, as cct_wa.py) and the certified CCT = first exit of the fault-on augmented
    trajectory from {V <= 1} of Pcert (the proved post-event certificate of this controller). ref_post: measurement
    reference after clearing (None = keep the pre-event reference, the washout design)."""
    rp = ref if ref_post is None else ref_post
    X0 = np.concatenate([ref[0], np.full(n, ref[1])])[None]; st = State(X0, np.zeros((1, n)), c, ref)
    snaps = advance(st, c, fault_sys, ref, int(TF / DT), keep=True)
    allX = np.concatenate([q.X for q in snaps]); allz = np.concatenate([q.z for q in snaps])
    allH = None if c.HL == 0 else np.concatenate([q.H for q in snaps]); allk = np.concatenate([q.kstep for q in snaps])
    def batch(idx):
        s_ = State.__new__(State); s_.X, s_.z = allX[idx], allz[idx]; s_.H = None if allH is None else allH[idx]; s_.kstep = allk[idx]
        return rebase(s_, c, ref, rp) if ref_post is not None else s_
    idx = np.arange(0, len(allX), 10); ok = stable(batch(idx), c, post_sys, rp, eq)
    if ok.all(): sim, cap = TF, True
    else:
        fb = int(np.argmax(~ok))
        if fb == 0: sim, cap = 0.0, False
        else:
            fine = np.arange(idx[fb - 1], idx[fb] + 1); okf = stable(batch(fine), c, post_sys, rp, eq)
            sim, cap = float((fine[okf].max() if okf.any() else idx[fb - 1]) * DT), False
    cert = None
    if Pcert is not None:
        x = aug_dev(allX, allz, c, ref, eq, c.K)
        if x.shape[1] == Pcert.shape[0]:
            V = np.einsum("ti,ij,tj->t", x, Pcert, x); out = np.nonzero(V > 1)[0]
            cert = float((out[0] - 1) * DT) if len(out) else TF
    res = dict(sim_cct_s=sim, sim_capped=cap, cert_cct_s=cert)
    if keep_traj: res["x_dev"] = aug_dev(allX, allz, c, ref, eq, c.K)      # fault-on deviation from the post-event eq
    return res


def step_survives(c, post_sys, ref, eq, ref_post=None):
    """Load step at t = 0 from the pre-event operating point (state = ref, washout settled z = 0)."""
    X0 = np.concatenate([ref[0], np.full(n, ref[1])])[None]; st = State(X0, np.zeros((1, n)), c, ref)
    if ref_post is not None: st = rebase(st, c, ref, ref_post)
    return bool(stable(st, c, post_sys, ref if ref_post is None else ref_post, eq)[0])
