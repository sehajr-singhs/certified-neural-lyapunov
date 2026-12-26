"""E19: validated integrator for the n-machine swing model with saturating droop

    delta_i' = 2 pi omega_i
    M_i omega_i' = Pm_i - sat(c_i omega_i, umax_i) - sum_{j != i} [F_ij sin(delta_i - delta_j) + G_ij cos(delta_i - delta_j)]

(the diagonal G_ii (cos 0 - 1) term of lure_q is identically zero, so F and G are used with zeroed diagonals).

Method (C^0 Lohner algorithm with an interval Taylor method of order p, all in ivm interval arithmetic):
  set representation   x in { xh + B r : r in [r] },  xh float, B float (orthogonal from QR), [r] interval
  per step of length h:
  1. a priori enclosure [Y] by first-order Picard: [Y] := [x0] + [0,h] f([Y]) must land inside [Y]; f uses the interval
     clip of the droop, so [Y] contains every solution of the true system from [x0] over [0, h].
  2. droop classification on [Y]: generator i is linear (|c_i w| < umax_i on [Y]), saturated (c_i w >= umax_i or
     <= -umax_i on [Y]) or STRADDLING the kink. The NOMINAL field uses c_i w for linear, +-umax for saturated and the
     constant mid(sat(c_i [W_i])) for straddling generators; the nominal field is analytic on [Y].
  3. Taylor coefficients x_k of the nominal flow by automatic differentiation (sin/cos recurrences), with first-order
     derivatives w.r.t. the initial point (forward mode) so that D phi_h is enclosed to order p as well:
        phi(h; xh) in sum_{k<p} x_k(xh) h^k + h^p x_p([Y])
        D phi(h; y) in sum_{k<p} D x_k([x0]) h^k + h^p D x_p([Y]) [V]
     where [V] encloses D phi(tau; z) for tau in [0,h], z on any nominal path inside [Y] (Picard on V' = J V).
  4. straddling generators: true input u_i(t) in U_i = sat(c_i [W_i]); by Alekseev's formula the true solution differs
     from the nominal one by int_0^h D phi_nom(h - s; x(s)) (b(s) - b_mid) ds in h [V] [db], db_i = [-rad U_i, rad U_i] / M_i.
  5. mean value form and QR: x(h) in [Phi] + [Delta] + ([Dphi] B) [r]; new B = Q of QR of mid([Dphi] B) (columns sorted by
     |column| * rad r_j), [r] := [Q^-1]([Phi] + [Delta] - xh_new) + ([Q^-1][Dphi]B)([r] - mid r) with a rigorous
     enclosure of Q^-1 from ||I - Q^T Q||.
A step fails (and the caller halves h) if the Picard iteration does not close or the straddle term is too wide.
"""
import numpy as np
from ivm import IV, iv_sin_cos, matmul, TWO_PI, up, U, gam, LIBM_ABS


def cat(xs, axis=-1):
    return IV(np.concatenate([x.m for x in xs], axis), np.concatenate([x.r for x in xs], axis))


def hull0h(x, h):
    """{s * v : s in [0, h], v in x} as an interval (h > 0 float)."""
    a = x * h
    lo = np.minimum(a.lo(), 0.0); hi = np.maximum(a.hi(), 0.0)
    return IV.hull(lo, hi)


class Model:
    def __init__(self, M, Pm, F, G, coff, umax):
        self.M = np.asarray(M, float); self.Pm = np.asarray(Pm, float)
        F = np.array(F, float); G = np.array(G, float); np.fill_diagonal(F, 0); np.fill_diagonal(G, 0)
        self.F = F; self.G = G; self.c = np.asarray(coff, float); self.umax = np.asarray(umax, float)
        self.n = len(self.M)

    # ------------- interval field with the TRUE (clipped) droop, for the a priori enclosure -------------
    def f_incl(self, X):
        n = self.n; d = X[:n]; w = X[n:]
        th = IV(d.m[:, None] - d.m[None, :], up(d.r[:, None] + d.r[None, :] + U * np.abs(d.m[:, None] - d.m[None, :])))
        s, c = iv_sin_cos(th)
        Pe = (s * self.F + c * self.G).sum(1)
        cw = w * self.c
        u = IV.hull(np.clip(cw.lo(), -self.umax, self.umax), np.clip(cw.hi(), -self.umax, self.umax))
        dw = (IV(self.Pm) - u - Pe).div_float(self.M)
        return cat([TWO_PI * w, dw], 0)

    def classify(self, Y):
        n = self.n; cw = Y[n:] * self.c
        lo, hi = cw.lo(), cw.hi()
        cls = np.zeros(n, int); cls[lo >= self.umax] = 1; cls[hi <= -self.umax] = -1
        lin = (lo > -self.umax) & (hi < self.umax); strad = (cls == 0) & ~lin
        cls[strad] = 2
        Ulo = np.clip(lo, -self.umax, self.umax); Uhi = np.clip(hi, -self.umax, self.umax)
        umid = 0.5 * Ulo + 0.5 * Uhi
        urad = np.where(strad, up(np.maximum(Uhi - umid, umid - Ulo) + U * np.abs(umid)), 0.0)
        return cls, np.where(strad, umid, 0.0), urad

    # ------------- Taylor coefficients of the nominal flow, with gradients (fast raw-array version) -------------
    def _pairs(self):
        if not hasattr(self, "_pr"):
            n = self.n
            I, J = np.nonzero(np.triu((self.F != 0) | (self.G != 0) | (self.F.T != 0) | (self.G.T != 0), 1))
            As = np.zeros((n, len(I))); Ac = np.zeros((n, len(I)))
            As[I, np.arange(len(I))] = self.F[I, J]; As[J, np.arange(len(I))] = -self.F[J, I]   # sin(d_J - d_I) = -S
            Ac[I, np.arange(len(I))] = self.G[I, J]; Ac[J, np.arange(len(I))] = self.G[J, I]
            self._pr = (I, J, As, Ac, np.abs(As), np.abs(Ac))
        return self._pr

    def taylor(self, X0, cls, umid, p):
        """X0: IV of shape (Bt, 2n) (a batch of boxes sharing one droop classification). Returns (m, r), arrays of
        shape (p+1, Bt, 2n, D), D = 1 + 2n: column 0 the Taylor coefficient x_k, columns 1.. its gradient w.r.t. x_0.
        Only the pairs I < J are expanded (sin is odd, cos even):
            S_0 = sin th_0, C_0 = cos th_0,  S_k = (1/k) sum_{m=1..k} (m th_m) C_{k-m},  C_k = -(1/k) sum_m (m th_m) S_{k-m}
            Pe_k = As S_k + Ac C_k  (incidence matrices carrying F_IJ, -F_JI, G_IJ, G_JI)."""
        n = self.n; N = 2 * n; D = 1 + N; Bt = X0.m.shape[0]
        I, J, As, Ac, aAs, aAc = self._pairs(); NP = len(I)
        xm = np.zeros((p + 1, Bt, N, D)); xr = np.zeros((p + 1, Bt, N, D))
        xm[0, :, :, 0] = X0.m; xr[0, :, :, 0] = X0.r; xm[0, :, :, 1:] = np.eye(N)
        # TH[:, :, m-1] = m theta_m (ascending); SC stored REVERSED: SC[:, :, p-1-k] = (S_k, C_k), so that
        # (C_{k-1}, ..., C_0) is the contiguous block SC[:, :, p-k:]
        THm = np.zeros((Bt, NP, p, D)); THr = np.zeros_like(THm); THa = np.zeros_like(THm)
        SCm = np.zeros((Bt, NP, p, 2, D)); SCr = np.zeros_like(SCm); SCa = np.zeros_like(SCm); SCs = np.zeros_like(SCm)
        lin = (cls == 0)
        u0 = np.where(cls == 1, self.umax, np.where(cls == -1, -self.umax, np.where(cls == 2, umid, 0.0)))
        c = self.c[None, :, None]
        tpm, tpr = TWO_PI.m, TWO_PI.r
        gn = gam(n + NP)
        for k in range(p):
            dm, dr = xm[k, :, :n], xr[k, :, :n]
            tm = dm[:, I] - dm[:, J]
            tr = up(dr[:, I] + dr[:, J] + U * np.abs(tm))
            sl = p - 1 - k
            if k == 0:
                t0 = tm[..., 0]; t0r = tr[..., 0]
                s0 = np.sin(t0); c0 = np.cos(t0); q = 0.5 * t0r * t0r
                s0r = up(np.abs(c0) * t0r + q + LIBM_ABS * (2 + t0r)); c0r = up(np.abs(s0) * t0r + q + LIBM_ABS * (2 + t0r))
                gm_, gr_ = tm[..., 1:], tr[..., 1:]
                for (vm_, vr_, sgn, slot) in ((c0, c0r, 1.0, 0), (s0, s0r, -1.0, 1)):   # dS = C dth, dC = -S dth
                    pm_ = sgn * vm_[..., None] * gm_
                    SCm[:, :, sl, slot, 1:] = pm_
                    SCr[:, :, sl, slot, 1:] = up(np.abs(vm_)[..., None] * gr_ + vr_[..., None] * (np.abs(gm_) + gr_) + U * np.abs(pm_))
                SCm[:, :, sl, 0, 0] = s0; SCr[:, :, sl, 0, 0] = s0r; SCm[:, :, sl, 1, 0] = c0; SCr[:, :, sl, 1, 0] = c0r
            else:
                THm[:, :, k - 1] = tm * k; THr[:, :, k - 1] = up(tr * k + U * np.abs(tm * k))
                THa[:, :, k - 1] = np.abs(THm[:, :, k - 1])
                a0m = THm[:, :, None, :k, 0]; a0r = THr[:, :, None, :k, 0]; a0a = THa[:, :, None, :k, 0]
                agm = THm[:, :, :k, 1:]; agr = THr[:, :, :k, 1:]; aga = THa[:, :, :k, 1:]
                sh = (Bt, NP, k, 2 * D)
                bm2 = SCm[:, :, p - k:].reshape(sh); br2 = SCr[:, :, p - k:].reshape(sh)
                ba2 = SCa[:, :, p - k:].reshape(sh); bs2 = SCs[:, :, p - k:].reshape(sh)
                b0m = SCm[:, :, p - k:, :, 0].swapaxes(-1, -2); b0r = SCr[:, :, p - k:, :, 0].swapaxes(-1, -2)
                b0a = SCa[:, :, p - k:, :, 0].swapaxes(-1, -2); b0s = SCs[:, :, p - k:, :, 0].swapaxes(-1, -2)
                sm = (a0m @ bm2).reshape(Bt, NP, 2, D)
                sm[..., 1:] += b0m @ agm
                R = (a0a @ br2 + a0r @ bs2).reshape(Bt, NP, 2, D)
                R[..., 1:] += b0r @ aga + b0s @ agr
                Ra = (a0a @ ba2).reshape(Bt, NP, 2, D)
                Ra[..., 1:] += b0a @ aga
                gk = gam(k)
                sr = up(R * (1 + gk) + (2 * U + 2 * gk) * Ra * (1 + gk) + 2 * U * np.abs(sm))
                SCm[:, :, sl, 0] = sm[:, :, 1] / k; SCm[:, :, sl, 1] = -sm[:, :, 0] / k
                SCr[:, :, sl, 0] = up(sr[:, :, 1] / k + U * np.abs(SCm[:, :, sl, 0]))
                SCr[:, :, sl, 1] = up(sr[:, :, 0] / k + U * np.abs(SCm[:, :, sl, 1]))
            SCa[:, :, sl] = np.abs(SCm[:, :, sl]); SCs[:, :, sl] = SCa[:, :, sl] + SCr[:, :, sl]
            Sm_, Sr_, Sa_ = SCm[:, :, sl, 0], SCr[:, :, sl, 0], SCa[:, :, sl, 0]
            Cm_, Cr_, Ca_ = SCm[:, :, sl, 1], SCr[:, :, sl, 1], SCa[:, :, sl, 1]
            Pm_ = As @ Sm_ + Ac @ Cm_
            Pr_ = up((aAs @ Sr_ + aAc @ Cr_) * (1 + gn) + 2 * gn * (aAs @ Sa_ + aAc @ Ca_) + U * np.abs(Pm_))
            # droop u_k
            wkm, wkr = xm[k, :, n:], xr[k, :, n:]
            um = np.zeros((Bt, n, D)); ur = np.zeros((Bt, n, D))
            if k == 0: um[:, :, 0] = u0
            cw = c * wkm
            um[:, lin] = cw[:, lin]; ur[:, lin] = up(c[:, lin] * wkr[:, lin] + U * np.abs(cw[:, lin]))
            rm = -um - Pm_; rr = up(ur + Pr_ + U * np.abs(rm))
            if k == 0:
                rm[:, :, 0] += self.Pm; rr[:, :, 0] = up(rr[:, :, 0] + U * np.abs(rm[:, :, 0]))
            den = self.M[None, :, None] * (k + 1)
            xm[k + 1, :, n:] = rm / den; xr[k + 1, :, n:] = up(rr / den + U * np.abs(xm[k + 1, :, n:]))
            ddm = tpm * wkm; ddr = np.abs(tpm) * wkr + tpr * (np.abs(wkm) + wkr) + U * np.abs(ddm)
            xm[k + 1, :, :n] = ddm / (k + 1); xr[k + 1, :, :n] = up(up(ddr) / (k + 1) + U * np.abs(xm[k + 1, :, :n]))
        return xm, xr


class Lohner:
    def __init__(self, model, p=8, strad_tol=1e-9, max_picard=30):
        self.md = model; self.p = p; self.strad_tol = strad_tol; self.max_picard = max_picard
        self.N = 2 * model.n

    def box(self, st):
        xh, B, r = st
        return IV(xh) + matmul(B, r)

    @staticmethod
    def _widen(A, Bn, frac=0.1, eps=1e-15):
        """Hull of A and Bn, enlarged by frac of its radius plus eps (relative to magnitude)."""
        lo = np.minimum(A.lo(), Bn.lo()); hi = np.maximum(A.hi(), Bn.hi())
        H = IV.hull(lo, hi)
        return IV(H.m, up(H.r * (1 + frac) + eps * (1 + np.abs(H.m))))

    def apriori(self, X0, h):
        f0 = self.md.f_incl(X0)
        Y = X0 + hull0h(f0, h)
        Y = self._widen(Y, Y, 1.0, 1e-13)
        for _ in range(self.max_picard):
            Yn = X0 + hull0h(self.md.f_incl(Y), h)
            if np.all(Yn.subset_of(Y)):
                return Yn
            Y = self._widen(Yn, Yn, 0.25, 1e-13)
        return None

    def vbound(self, J, h):
        N = self.N; I = IV(np.eye(N))
        H1 = hull0h(J, h)
        V = I + H1 + matmul(H1, H1)
        V = self._widen(V, V, 0.5, 1e-15)
        for _ in range(self.max_picard):
            Vn = I + hull0h(matmul(J, V), h)
            if np.all(Vn.subset_of(V)):
                return Vn
            V = self._widen(Vn, Vn, 0.25, 1e-15)
        return None

    def step(self, st, h):
        """One step of length h (exact float). Returns (new_state, Y, info) or (None, None, reason)."""
        md = self.md; p = self.p; N = self.N
        xh, B, r = st
        X0 = self.box(st)
        Y = self.apriori(X0, h)
        if Y is None: return None, None, "picard"
        cls, umid, urad = md.classify(Y)
        Xb = IV(np.stack([Y.m, X0.m, xh]), np.stack([Y.r, X0.r, np.zeros(N)]))
        tm, tr = md.taylor(Xb, cls, umid, p)
        J = IV(tm[1, 0, :, 1:], tr[1, 0, :, 1:])
        V = self.vbound(J, h)
        if V is None: return None, None, "picardV"
        hp = [IV(np.float64(1.0))]
        for k in range(1, p + 1): hp.append(hp[-1] * h)
        Phi = IV(tm[0, 2, :, 0], tr[0, 2, :, 0])
        Dphi = IV(np.eye(N))
        for k in range(1, p):
            Phi = Phi + IV(tm[k, 2, :, 0], tr[k, 2, :, 0]) * hp[k]
            Dphi = Dphi + IV(tm[k, 1, :, 1:], tr[k, 1, :, 1:]) * hp[k]
        Phi = Phi + IV(tm[p, 0, :, 0], tr[p, 0, :, 0]) * hp[p]
        Dphi = Dphi + matmul(IV(tm[p, 0, :, 1:], tr[p, 0, :, 1:]), V) * hp[p]
        strad = cls == 2
        Delta = IV(np.zeros(N))
        if strad.any():
            db = IV(np.zeros(N)); db.r[md.n:][strad] = up(urad[strad] / md.M[strad])
            Delta = matmul(V, db) * h
            Delta = IV(Delta.m * 0.0, up(np.abs(Delta.m) + Delta.r))
            if Delta.r.max() > self.strad_tol: return None, None, "straddle"
        Mb = matmul(Dphi, B)
        A = Mb.m
        key = np.linalg.norm(A, axis=0) * (r.r + 1e-300)
        perm = np.argsort(-key)
        Q, _ = np.linalg.qr(A[:, perm])
        Qinv = qinv(Q)
        cen = Phi + Delta + matmul(Mb, IV(r.m))
        xh_new = cen.m.copy()
        s = cen - xh_new
        r_new = matmul(Qinv, s) + matmul(matmul(Qinv, Mb), IV(np.zeros(N), r.r))
        info = dict(strad=int(strad.sum()), rem=float((np.abs(tm[p, 0, :, 0]) + tr[p, 0, :, 0]).max() * h ** p))
        return (xh_new, Q, r_new), Y, info


def qinv(Q):
    """Rigorous interval enclosure of Q^-1 for a float matrix Q that is orthogonal up to rounding."""
    N = Q.shape[0]
    E = IV(np.eye(N)) - matmul(Q.T, Q)
    eps = float(np.nextafter((np.abs(E.m) + E.r).sum(1).max() * FAC_, np.inf))
    assert eps < 0.5
    dl = float(np.nextafter(eps / (1 - eps) * FAC_, np.inf))
    QT = Q.T
    return IV(QT, up(dl * np.abs(QT).sum(0)[None, :] * np.ones((N, 1))))


FAC_ = 1 + 2.0 ** -40
