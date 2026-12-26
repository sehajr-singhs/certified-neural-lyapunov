"""E13d: the sound quadratic certificate on the FULL NE39 system, all 10 generators moving (no slice, no pinning).

Coordinates: the swing model only depends on angle differences, so a uniform shift of all angles is a neutral
direction (the reason the 20-D attempt in quad_cert.py was not Hurwitz). Remove it, and only it:
    e = [ (d_i - d_1) - (d_i* - d_1*)  for i = 2..10 ;  w_i - w_i*  for i = 1..10 ]     (19 coordinates)
The common-frequency mode is NOT removed: the droop acts on absolute frequency, so it is a real, damped mode.
Dynamics of e: (d_i - d_1)' = 2 pi (w_i - w_1), and the omega rows as in src/dynamics.py. Linearize at x* (droop
unsaturated, checked) to get A, solve (A + beta/2 I)^T P + P (A + beta/2 I) = -I, beta = 1 (the Prop 2 rate).
Remainder (omega rows only): with relative-angle errors r_i (r_1 = 0), d_i - d_j moves by r_i - r_j, so
    |res_i| <= (1/(2 M_i)) sum_{j != i} (|F_ij| + |G_ij|) (r_i - r_j)^2 <= (|e|^2 / (2 M_i)) sum_{j != i} w_ij c_ij,
c_ij = 1 if i or j is generator 1 (one of r_i, r_j is zero), else 2. Same argument as quad_cert.py after that.
"""
import json, os, sys
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import quad_cert as qc

n, M, F, G, coff, umax = qc.n, qc.M, qc.F, qc.G, qc.coff, qc.umax
BETA = 1.0
J = qc.jacobian_full()                      # Jacobian in [delta(10), omega(10)]
# maps: e (19) -> dx (20) with delta_1 perturbation 0, and dx (20) -> e (19)
S = np.zeros((2 * n, 2 * n - 1)); T = np.zeros((2 * n - 1, 2 * n))
for i in range(1, n):
    S[i, i - 1] = 1.0                       # delta_i = r_i (delta_1 held, rotation is neutral)
    T[i - 1, i] = 1.0; T[i - 1, 0] = -1.0   # r_i = delta_i - delta_1
for i in range(n):
    S[n + i, (n - 1) + i] = 1.0; T[(n - 1) + i, n + i] = 1.0
A = T @ J @ S
k = A.shape[0]
shift = A + 0.5 * BETA * np.eye(k)
max_re = float(np.max(np.linalg.eigvals(shift).real))
assert max_re < 0, f"not Hurwitz: {max_re}"
P = solve_continuous_lyapunov(shift.T, -np.eye(k)); P = 0.5 * (P + P.T)
lamP = np.linalg.eigvalsh(P)
w = np.abs(F) + np.abs(G)
a = np.sqrt(sum((sum(w[i, j] * (1.0 if (i == 0 or j == 0) else 2.0) for j in range(n) if j != i) / (2 * M[i])) ** 2 for i in range(n)))
r_star = 1.0 / (2 * lamP.max() * a)
rho = lamP.min() * r_star ** 2
ext = np.sqrt(rho * np.diag(np.linalg.inv(P)))
om_star = qc.xstar[n:]
sat_ok = bool(np.all(np.abs(coff) * (np.abs(om_star) + ext[n - 1:]) <= umax))
half = np.array([0.3] * (n - 1) + [0.4] * n)
out = dict(dim_full_state=2 * n, coords=k, max_real_shift=max_re, rho=float(rho), r_star=float(r_star), a=float(a),
           extent_frac_of_half_min=float(np.min(ext / half)), extent_frac_of_half_max=float(np.max(ext / half)),
           relative_angle_extent_rad=[round(float(v), 5) for v in ext[:n - 1]], freq_extent_hz=[round(float(v), 5) for v in ext[n - 1:]],
           droop_unsaturated=sat_ok)
print(json.dumps(out, indent=1))
np.save(os.path.join(ROOT, "results", "e13", "quad_full_P.npy"), P)
json.dump(out, open(os.path.join(ROOT, "results", "e13", "quad_cert_full.json"), "w"), indent=1)


# ---------------------------------------------------------------- tighter bound (E13e), same certificate V = e^T P e
# |res_i| <= q_i(e) / (2 M_i) with q_i(e) = sum_j w_ij (r_i - r_j)^2 = e^T W_i e (W_i PSD, built below). On a level set
# V = c: q_i <= c * lam_max(P^-1 W_i) =: c * mu_i, so ||res|| <= c * ||b||, b_i = mu_i / (2 M_i). The decrease needs
#   e^T e >= 2 e^T P B res  (B places res in the omega rows), with e^T e >= c / lam_max(P) and
#   |e^T P B res| <= ||B^T P e|| ||res|| <= sqrt(c * kappa) * c * ||b||,  kappa = lam_max(P^1/2 B B^T P^1/2).
# So the set {V <= c} is certified for sqrt(c) <= 1 / (2 lam_max(P) sqrt(kappa) ||b||).
from scipy.linalg import sqrtm
def rel(i):                                  # row vector picking r_i from e (r_1 = 0)
    v = np.zeros(k)
    if i > 0: v[i - 1] = 1.0
    return v
Pinv = np.linalg.inv(P)
mu = []
for i in range(n):
    W = np.zeros((k, k))
    for j in range(n):
        if j == i: continue
        d = rel(i) - rel(j); W += w[i, j] * np.outer(d, d)
    mu.append(float(np.max(np.linalg.eigvals(Pinv @ W).real)))
b = np.array(mu) / (2 * M)
B = np.zeros((k, n)); B[n - 1:, :] = np.eye(n)
Ph = np.real(sqrtm(P))
kappa = float(np.max(np.linalg.eigvalsh(Ph @ B @ B.T @ Ph)))
c_max = (1.0 / (2 * lamP.max() * np.sqrt(kappa) * np.linalg.norm(b))) ** 2
ext2 = np.sqrt(c_max * np.diag(Pinv))
sat2 = bool(np.all(np.abs(coff) * (np.abs(om_star) + ext2[n - 1:]) <= umax))
out2 = dict(method="tight quadratic-form remainder bound", rho=float(c_max), gain_over_crude=float(c_max / rho),
            relative_angle_extent_rad=[round(float(v), 5) for v in ext2[:n - 1]], freq_extent_hz=[round(float(v), 5) for v in ext2[n - 1:]],
            extent_frac_of_half_min=float(np.min(ext2 / half)), extent_frac_of_half_max=float(np.max(ext2 / half)), droop_unsaturated=sat2)
print(json.dumps(out2, indent=1))
json.dump(dict(crude=out, tight=out2), open(os.path.join(ROOT, "results", "e13", "quad_cert_full.json"), "w"), indent=1)

# cap the level so every droop stays unsaturated on the set (the certificate assumes the linear droop region)
head = umax / np.abs(coff) - np.abs(om_star)                       # frequency headroom per generator [Hz]
c_sat = float(np.min(head ** 2 / np.diag(Pinv)[n - 1:]))
c_final = min(c_max, c_sat)
ext3 = np.sqrt(c_final * np.diag(Pinv))
out3 = dict(method="tight bound, capped at droop saturation", rho=float(c_final), binding=("saturation" if c_sat < c_max else "remainder"),
            gain_over_crude=float(c_final / rho), droop_headroom_hz=[round(float(v), 4) for v in head],
            relative_angle_extent_rad=[round(float(v), 5) for v in ext3[:n - 1]], freq_extent_hz=[round(float(v), 5) for v in ext3[n - 1:]],
            extent_frac_of_half_min=float(np.min(ext3 / half)), extent_frac_of_half_max=float(np.max(ext3 / half)),
            droop_unsaturated=bool(np.all(np.abs(coff) * (np.abs(om_star) + ext3[n - 1:]) <= umax + 1e-12)))
print(json.dumps(out3, indent=1))
json.dump(dict(crude=out, tight=out2, final=out3), open(os.path.join(ROOT, "results", "e13", "quad_cert_full.json"), "w"), indent=1)
