"""E16f: adaptive per-pair sector boxes. A uniform |r_i - r_j| <= Dmax box is wasteful: pairs whose box is not touched
by the ellipsoid pay for a wide sector they never use, and pairs whose box is touched cap the set. Iterate:
tighten every inactive pair's box to its actual extent (+2 %, a strictly narrower sector) and widen every active one
(x grow). Accept a step only if the PROVED set grows (log det P^-1 up, interval check passes); else halve the growth.
Env: E16_B (beta), E16_D0, E16_W (frequency floor), E16_IT.
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import lure_q as L

n = L.n
BETA = float(os.environ.get("E16_B", "1.0")); D0 = float(os.environ.get("E16_D0", "0.5"))
WF = float(os.environ.get("E16_W", "0.1")); IT = int(os.environ.get("E16_IT", "14"))
head = (L.umax - np.abs(L.coff * L.om0)) / np.abs(L.coff)
W = np.maximum(head, WF)
pairs = sorted({(min(i, j), max(i, j)) for i in range(n) for j in range(n) if i != j and (L.F[i, j] != 0 or L.G[i, j] != 0)})


def run(dm, W):
    rec, sol = L.solve(dm, W, beta=BETA)
    if sol is None: return None
    ver = L.verify(dm, W, sol["P"], sol["lam"], beta=BETA)
    if not (ver["lmi_neg_def"] and ver["P_pos_def"] and ver["boxes_ok"]): return None
    return sol, float(np.linalg.slogdet(np.linalg.inv(sol["P"]))[1]), ver


dm = {p: D0 for p in pairs}
cur = run(dm, W)
assert cur is not None, "start point infeasible"
log = [dict(it=0, logdet=cur[1])]; print(json.dumps(log[-1]), flush=True)
grow = 1.3
for it in range(1, IT + 1):
    Pinv = np.linalg.inv(cur[0]["P"])
    new = {}
    for (i, j) in pairs:
        c = L.rvec(i) - L.rvec(j); ext = float(np.sqrt(c @ Pinv @ c))
        new[(i, j)] = dm[(i, j)] * grow if ext >= 0.98 * dm[(i, j)] else max(ext * 1.02, 0.02)
    Wn = W.copy()
    if os.environ.get("E16_ADAPT_W", "1") == "1":
        for i in range(n):
            ext = float(np.sqrt(Pinv[n - 1 + i, n - 1 + i]))
            Wn[i] = W[i] * grow if ext >= 0.98 * W[i] else max(ext * 1.02, head[i])
    t0 = time.time(); r = run(new, Wn)
    acc = r is not None and r[1] > cur[1] + 1e-3
    if acc: dm, cur, W = new, r, Wn
    else: grow = 1 + (grow - 1) / 2
    log.append(dict(it=it, accepted=bool(acc), logdet=cur[1], tried=(r[1] if r else None), grow=grow, seconds=round(time.time() - t0, 1)))
    print(json.dumps(log[-1]), flush=True)
    if grow < 1.02: break

tag = f"b{BETA:g}_d{D0:g}_w{WF:g}" + ("_aw" if os.environ.get("E16_ADAPT_W", "1") == "1" else "")
out = dict(beta=BETA, d0=D0, w_floor=WF, W=W.tolist(), log=log, final_logdet=cur[1], verified=cur[2],
           pair_dmax={f"{i+1}-{j+1}": round(v, 4) for (i, j), v in dm.items()}, **L.extents(cur[0]["P"]))
json.dump(out, open(os.path.join(ROOT, "results", "e16", f"adapt_{tag}.json"), "w"), indent=1, default=float)
np.save(os.path.join(ROOT, "results", "e16", f"adapt_P_{tag}.npy"), cur[0]["P"])
np.save(os.path.join(ROOT, "results", "e16", f"adapt_lam_{tag}.npy"), cur[0]["lam"])
print("FINAL", json.dumps({k: out[k] for k in ("final_logdet", "freq_extent_hz", "rel_angle_extent_rad")}))
