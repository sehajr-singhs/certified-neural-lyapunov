"""E16n evaluation: coverage of the UNION of proved certificates on the held-out directions (and the training half),
and the proved clearing time of the union on the 39 bus faults (first exit from every member = last time the trajectory
is inside at least one member, taken over the prefix: the clearing state must be inside some member)."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import family as FM

R = os.path.join(ROOT, "results")
D, s_true, tr, te = FM.directions()
base = {"adaptive_b0.1": np.load(os.path.join(R, "e16", "adapt_P_b0.1_d0.7_w0.6_aw.npy")),
        "adaptive_b1": np.load(os.path.join(R, "e16", "adapt_P_b1_d0.5_w0.1_aw.npy"))}
fam = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(os.path.join(R, "e16", FM.TAG + "_P_*.npy")))}
ext = lambda P: 1 / np.sqrt(np.einsum("bi,ij,bj->b", D, P, D))       # scale reached along each direction
cov = lambda Ps: np.max([ext(P) for P in Ps], 0) / s_true
out = dict(n_members=len(fam), members=sorted(fam))
for name, Ps in (("single_b0.1", [base["adaptive_b0.1"]]), ("base_union", list(base.values())),
                 ("family_union", list(base.values()) + list(fam.values()))):
    c = cov(Ps)
    out[name] = dict(test_median=float(np.median(c[te])), test_p10=float(np.percentile(c[te], 10)), test_max=float(c[te].max()),
                     train_median=float(np.median(c[tr])), max_over_all=float(c.max()))
# union clearing time on the 39 bus faults: needs the fault-on trajectories, recomputed with cct_bus.one_bus
if os.environ.get("E16_FAMILY_CCT", "1") == "1":
    import cct_bus as CB
    from multiprocessing import Pool
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(CB.one_bus, range(1, 40))
    Ps = list(base.values()) + list(fam.values()); rows = []
    for rec, E in res:
        inside = np.zeros(len(E), bool)
        for P in Ps: inside |= np.einsum("ti,ij,tj->t", E, P, E) <= 1
        first_out = np.nonzero(~inside)[0]
        cert = float((first_out[0] - 1) * CB.DT) if len(first_out) else CB.T_FAULT
        rows.append(dict(bus=rec["bus"], sim_cct_s=rec["sim_cct_s"], sim_capped=rec["sim_capped"], cert_union_s=cert))
    unc = [r for r in rows if not r["sim_capped"]]
    out["bus_union"] = dict(min_cert_s=min(r["cert_union_s"] for r in rows),
                            median_ratio_uncapped=float(np.median([r["cert_union_s"] / r["sim_cct_s"] for r in unc])), rows=rows)
json.dump(out, open(os.path.join(R, "e16", FM.TAG + "_eval.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "bus_union"}, indent=1))
if "bus_union" in out: print("bus union", {k: v for k, v in out["bus_union"].items() if k != "rows"})
