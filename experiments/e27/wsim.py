"""E27 simulator: classical NE39 swing model under u = sat(c w + y - z), y = K e_m + phi(e_m), z' = (y - z) / Tw.

e_m: PMU measurement of e against the PRE-event reference (d_ref, om_ref). Optional PMU model (as E22 cct_wa_delay.py):
sampled at PMU_HZ, delivered DELAY_MS later, held. Optional dropout: the measured entries of the dropped machines
(r_i and w_i; machine 1 only w_1, its angle is the angle reference) are zero. The local droop c w is instantaneous.
RK4 at 1 ms. Tw = 0 means no washout (u = sat(c w + y)).
Stability after clearing: simulate HORIZON s on the post-event system; stable if max |e~| < 1e-3 (deviation from the
post-event equilibrium, E16/E22 criterion), OR if a proved post-event certificate (P over (e~, z~)) is given and the
final augmented deviation satisfies V <= 1 (inside a proved invariant set that decays to the equilibrium).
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
    d, w = X[:, :n], X[:, n:]; dij = d[:, :, None] - d[:, None, :]
    Pe = (s.F * np.sin(dij)).sum(-1) + (s.G * (np.cos(dij) - np.eye(n))).sum(-1)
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
    """In place; keep=True returns the list of single-element snapshots (only for batch size 1)."""
    out = [st.take([0])] if keep else None
    b = np.arange(len(st.X))
    for _ in range(nsteps):
        if c.HL:
            j = np.floor((st.kstep - c.delay) / c.ps) * c.ps
            off = np.minimum((st.kstep - j).astype(int), c.HL - 1)
            y_hold = c.y(st.H[b, off])
        else:
            y_hold = None
        st.X, st.z = _rk4(st.X, st.z, y_hold, c, s, ref)
        if not np.isfinite(st.X).all():
            st.X = np.nan_to_num(st.X, nan=1e3, posinf=1e3, neginf=-1e3); st.z = np.nan_to_num(st.z, nan=1e3, posinf=1e3, neginf=-1e3)
        if c.HL:
            st.H = np.concatenate([(err(st.X, *ref) * c.mask)[:, None], st.H[:, :-1]], 1)
        st.kstep = st.kstep + 1
        if keep: out.append(st.take([0]))
    return out


def aug_dev(X, z, c, ref, eq, K):
    """Augmented deviation (e~, z~) from the post-event equilibrium eq = (delta*, om*): z* = K e*_pre-ref."""
    ed = err(X, eq["delta"], eq["om0"])
    estar = err(np.concatenate([eq["delta"], np.full(n, eq["om0"])])[None], *ref)[0]
    zs = (np.asarray(K) @ estar) if c.wash else np.zeros(n)
    return np.concatenate([ed, z - zs], 1) if c.wash else ed


def stable(st, c, post, ref, eq, horizon=20.0, Pcert=None):
    st = st.take(np.arange(len(st.X))); advance(st, c, post, ref, int(horizon / DT))
    ed = err(st.X, eq["delta"], eq["om0"]); ok = np.nan_to_num(np.abs(ed), nan=9).max(1) < 1e-3
    if Pcert is not None:
        x = aug_dev(st.X, st.z, c, ref, eq, c.K)
        if x.shape[1] == Pcert.shape[0]:
            ok = ok | (np.einsum("bi,ij,bj->b", x, Pcert, x) <= 1.0)
    return ok


def fault_cct(c, fault_sys, post_sys, ref, eq, TF=1.0, Pcert=None, Pcert_proof=None, horizon=20.0):
    """Simulated CCT (10 ms grid then 1 ms, as cct_wa.py) and the certified CCT = first exit of the fault-on augmented
    trajectory from {V <= 1} of Pcert_proof (the proved post-event certificate of this controller)."""
    X0 = np.concatenate([ref[0], np.full(n, ref[1])])[None]; st = State(X0, np.zeros((1, n)), c, ref)
    snaps = advance(st, c, fault_sys, ref, int(TF / DT), keep=True)
    allX = np.concatenate([q.X for q in snaps]); allz = np.concatenate([q.z for q in snaps])
    allH = None if c.HL == 0 else np.concatenate([q.H for q in snaps]); allk = np.concatenate([q.kstep for q in snaps])
    def batch(idx):
        s_ = State.__new__(State); s_.X, s_.z = allX[idx], allz[idx]; s_.H = None if allH is None else allH[idx]; s_.kstep = allk[idx]
        return s_
    idx = np.arange(0, len(allX), 10); ok = stable(batch(idx), c, post_sys, ref, eq, horizon, Pcert)
    if ok.all(): sim, cap = TF, True
    else:
        fb = int(np.argmax(~ok))
        if fb == 0: sim, cap = 0.0, False
        else:
            fine = np.arange(idx[fb - 1], idx[fb] + 1); okf = stable(batch(fine), c, post_sys, ref, eq, horizon, Pcert)
            sim, cap = float((fine[okf].max() if okf.any() else idx[fb - 1]) * DT), False
    cert = None
    if Pcert_proof is not None:
        x = aug_dev(allX, allz, c, ref, eq, c.K)
        if x.shape[1] == Pcert_proof.shape[0]:
            V = np.einsum("ti,ij,tj->t", x, Pcert_proof, x); out = np.nonzero(V > 1)[0]
            cert = float((out[0] - 1) * DT) if len(out) else TF
    return dict(sim_cct_s=sim, sim_capped=cap, cert_cct_s=cert)


def step_survives(c, post_sys, ref, eq, horizon=20.0, Pcert=None):
    """Load step at t = 0 from the pre-event operating point (state = ref, washout settled z = 0)."""
    X0 = np.concatenate([ref[0], np.full(n, ref[1])])[None]; st = State(X0, np.zeros((1, n)), c, ref)
    return bool(stable(st, c, post_sys, ref, eq, horizon, Pcert)[0])
