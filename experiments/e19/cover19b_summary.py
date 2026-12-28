"""E19b summary: results/e19/cover19b.json from results/e19/cover19b_prior.json (what cover19 already covered) and the
per-bus cover19b runs in results/e19/cover19b/bus_XX.json.

Per bus: covered interval [0, t_cov] with t_cov = the cover19b covered_to_s if that run exists, else the cover19 prior;
fraction = t_cov / pointwise proved CCT (results/e19/bus, cct19.py); seconds of the cover19b run; why it stopped.
usage: python cover19b_summary.py
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results", "e19")


def main():
    P = json.load(open(os.path.join(RES, "cover19b_prior.json")))
    rows = []; settings = None
    for b in range(1, 40):
        p = P[str(b)]; tgt = p["t_target"]
        fn = os.path.join(RES, "cover19b", f"bus_{b:02d}.json")
        o = json.load(open(fn)) if os.path.exists(fn) else None
        if o is not None:
            settings = settings or {k: v for k, v in o["settings"].items() if k != "budget_s"}
            W = o.get("windows", [])
            pr = [w for w in W if w["proved"]]
            t_cov = o["covered_to_s"]
            row = dict(bus=b, t_cov_s=t_cov, pointwise_cct_s=tgt, fraction=t_cov / tgt,
                       prior_cover19_s=p["prior_covered_s"], prior_fraction=(p["prior_covered_s"] / tgt if p["prior_covered_s"] is not None else None),
                       gain_s=t_cov - (p["prior_covered_s"] or 0.0) if p["prior_covered_s"] is not None else None,
                       t_in_s=o.get("t_in_s"), source=("cover19 + cover19b" if p["prior_covered_s"] is not None else "cover19b"),
                       stop=o.get("stop"), finished=o.get("finished"), seconds=o.get("seconds"), budget_s=o["settings"].get("budget_s"),
                       n_windows=len(W), n_proved=len(pr),
                       min_window_s=min((w["d"] for w in pr), default=None),
                       last_window_s=(pr[-1]["d"] if pr else None),
                       max_pieces=max((w.get("pieces") or 1 for w in pr), default=None))
        elif p["prior_covered_s"] is not None:
            t_cov = p["prior_covered_s"]
            row = dict(bus=b, t_cov_s=t_cov, pointwise_cct_s=tgt, fraction=t_cov / tgt, prior_cover19_s=t_cov,
                       prior_fraction=t_cov / tgt, gain_s=0.0, t_in_s=p["t_in_s"], source="cover19 only",
                       stop=("already covered by cover19" if t_cov >= tgt else "no cover19b run"), finished=t_cov >= tgt,
                       seconds=None)
        else:
            row = dict(bus=b, t_cov_s=None, pointwise_cct_s=tgt, fraction=None, source="none", stop="never run")
        rows.append(row)
    fr = [r["fraction"] for r in rows if r["fraction"] is not None]
    pf = [r["prior_fraction"] for r in rows if r.get("prior_fraction") is not None]
    summ = dict(n_buses_with_coverage=len(fr), n_full=sum(f >= 1.0 for f in fr), n_ge_0_99=sum(f >= 0.99 for f in fr),
                n_ge_0_9=sum(f >= 0.9 for f in fr), median_fraction=float(np.median(fr)) if fr else None,
                min_fraction=float(np.min(fr)) if fr else None, mean_fraction=float(np.mean(fr)) if fr else None,
                prior_n=len(pf), prior_median_fraction=float(np.median(pf)) if pf else None)
    out = dict(method=("[0, t_cov] proved for EVERY clearing time: cover19 windows up to prior_cover19_s, then cover19b "
                       "(experiments/e19/cover19b.py) from there; fraction = t_cov / pointwise proved CCT (cct19)."),
               settings=settings, rows=rows, summary=summ)
    json.dump(out, open(os.path.join(RES, "cover19b.json"), "w"), indent=1)
    for r in rows:
        print(r["bus"], r["t_cov_s"], r["pointwise_cct_s"], None if r["fraction"] is None else round(r["fraction"], 4),
              r.get("prior_fraction") and round(r["prior_fraction"], 4), r["source"], r.get("stop"), r.get("seconds"))
    print(summ)


if __name__ == "__main__":
    main()
