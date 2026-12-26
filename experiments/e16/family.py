"""E16n: a FAMILY of proved certificates whose union covers more of the true region than any single ellipsoid.

Each member is an interval-proved invariant set {e^T P_k e <= 1} of the full system (same LMI as lure_q.py, with the
adaptive boxes of the beta=0.1 certificate), so the union is a proved inner estimate of the region of attraction. Member k
maximizes how far it reaches along a cluster of directions: for a scale s the points s * d_j must lie in the set, which is
the LMI [[1, s d_j^T], [s d_j, Q]] >= 0, linear in Q; we bisect s.
No in-sample bias: the 500 simulated directions of E15 are split in two; clusters are built from the TRAINING half only,
and union coverage is reported on the held-out half (and on the training half for reference).
Env: E16_K (number of members), E16_B (beta), E16_START (adapt json stem for boxes), E16_MEMBERS (comma list to run a
subset, for parallel kernels), E16_TAG.
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lure_q as L

n, k = L.n, L.k
K = int(os.environ.get("E16_K", "16")); BETA = float(os.environ.get("E16_B", "0.1"))
START = os.environ.get("E16_START", "adapt_b0.1_d0.7_w0.6_aw"); TAG = os.environ.get("E16_TAG", "fam")
R = os.path.join(ROOT, "results")


def directions():
    P13 = np.load(os.path.join(R, "e13", "quad_full_P.npy"))
    s_true = np.load(os.path.join(R, "e15", "true_roa_full_s.npy")); Nd = len(s_true)
    r0 = np.random.default_rng(0); U = r0.standard_normal((Nd, k)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    D = U @ np.linalg.cholesky(np.linalg.inv(P13)).T           # same directions as check.py
    perm = np.random.default_rng(7).permutation(Nd); tr, te = perm[: Nd // 2], perm[Nd // 2:]
    return D, s_true, tr, te


def clusters(D, s_true, tr):
    """k-means on the unit vectors of the training true-boundary points (spherical, deterministic seed)."""
    X = D[tr] * s_true[tr, None]; Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    rng = np.random.default_rng(11); C = Xn[rng.choice(len(Xn), K, replace=False)]
    for _ in range(50):
        lab = np.argmax(Xn @ C.T, 1)
        C = np.array([Xn[lab == c].mean(0) if (lab == c).any() else C[c] for c in range(K)])
        C /= np.linalg.norm(C, axis=1, keepdims=True)
    return lab


def load_boxes():
    js = json.load(open(os.path.join(R, "e16", START + ".json")))
    dm = {}
    for key, v in js["pair_dmax"].items():
        i, j = (int(t) - 1 for t in key.split("-")); dm[(i, j)] = float(v)
    return dm, np.array(js["W"], float)


def member(c, D, s_true, tr, lab, dm, W):
    idx = tr[lab == c]; pts = D[idx] * s_true[idx, None]        # true boundary points of this cluster
    lo, hi, best = 0.0, 1.0, None
    while hi - lo > 0.01:
        mid = (lo + hi) / 2
        rec, sol = L.solve(dm, W, beta=BETA, points=list(mid * pts))
        ok = False
        if sol is not None:
            ver = L.verify(dm, W, sol["P"], sol["lam"], beta=BETA); ok = ver["lmi_neg_def"] and ver["P_pos_def"] and ver["boxes_ok"]
        if ok: lo, best = mid, (sol, ver)
        else: hi = mid
    return idx, lo, best


if __name__ == "__main__":
    D, s_true, tr, te = directions(); lab = clusters(D, s_true, tr); dm, W = load_boxes()
    members = [int(v) for v in os.environ.get("E16_MEMBERS", ",".join(map(str, range(K)))).split(",")]
    out = []
    for c in members:
        t0 = time.time(); idx, frac, best = member(c, D, s_true, tr, lab, dm, W)
        rec = dict(member=c, n_train_dirs=int(len(idx)), proved_fraction_of_true=frac, seconds=round(time.time() - t0, 1))
        if best:
            P = best[0]["P"]; np.save(os.path.join(R, "e16", f"{TAG}_P_{c}.npy"), P); rec["verified"] = best[1]
        out.append(rec); print(json.dumps(rec, default=float), flush=True)
    json.dump(dict(K=K, beta=BETA, start=START, members=out), open(os.path.join(R, "e16", f"{TAG}_members_{'-'.join(map(str, members))}.json"), "w"), indent=1, default=float)
