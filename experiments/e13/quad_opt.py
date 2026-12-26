"""E13c: same closed-form certificate as quad_cert.py, but searching the Lyapunov-equation weight Q (diagonal,
log-uniform random search, 4000 draws per slice) for the largest certified set. Any positive-definite Q gives a sound
certificate, so this only changes which valid certificate is reported. Objective: the geometric-mean extent of the
set as a fraction of the half-widths (the k-th root of its box volume share), subject to inside-box and unsaturated."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import quad_cert as qc
rng = np.random.default_rng(0)
out = []
for buses in ([5], [5, 9], [4, 5, 9], [4, 5, 8, 9], [3, 4, 5, 8, 9], [2, 4, 5, 8, 9], [4, 5, 6, 8, 9], [4, 5, 7, 8, 9]):
    k = 2 * len(buses)
    base = qc.certify(buses)
    best = (base["box_volume_share"] ** (1 / k), None, base)
    for _ in range(4000):
        q = np.exp(rng.uniform(np.log(1e-2), np.log(1e2), k))
        r = qc.certify(buses, Q_scale=q)
        if not (r["ok"] and r["inside_box"] and r["droop_unsaturated"]):
            continue
        g = r["box_volume_share"] ** (1 / k)
        if g > best[0]:
            best = (g, q, r)
    g, q, r = best
    rec = dict(buses=buses, dim=k, identity_Q_geo_extent=base["box_volume_share"] ** (1 / k), best_geo_extent=g,
               best_Q=(q.tolist() if q is not None else None), best=r)
    out.append(rec)
    print(f"{k:>2}-D {buses}: geometric-mean extent Q=I {rec['identity_Q_geo_extent']:.4f} -> optimized {g:.4f} (x{g/rec['identity_Q_geo_extent']:.2f}); extent range {r['min_extent_frac_of_half']:.3f}-{r['max_extent_frac_of_half']:.3f}")
json.dump(out, open(os.path.join(ROOT, "results", "e13", "quad_opt.json"), "w"), indent=1)
