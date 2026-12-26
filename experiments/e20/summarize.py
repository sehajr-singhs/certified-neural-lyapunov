"""E20: summarize the ANDES runs (results/e20/cct_*.jsonl) into results/e20/summary.json. Every number is computed from
the jsonl files written by run_cct.py; nothing is typed in by hand."""
import json, os, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(ROOT, "results", "e20")


def load(fn):
    recs = {}
    for line in open(fn):
        line = line.strip()
        if line:
            r = json.loads(line); recs[r["bus"]] = r      # last record per bus wins
    return [recs[b] for b in sorted(recs)]


def summarize(rows):
    out = dict(n_buses=len(rows), buses=[r["bus"] for r in rows])
    for lab in ["cert_sector_adaptive_b1", "cert_sector_adaptive_b0.1", "classical_sim_cct"]:
        st = [r["bus"] for r in rows if r["fixed"].get(lab, {}).get("stable") is True]
        un = [r["bus"] for r in rows if r["fixed"].get(lab, {}).get("stable") is False]
        spur = [r["bus"] for r in rows if r["fixed"].get(lab, {}).get("spurious_clear")]
        modes = {}
        for r in rows:
            m = r["fixed"].get(lab, {}).get("fail_mode")
            if m:
                modes[m] = modes.get(m, 0) + 1
        out[f"clear_at_{lab}"] = dict(n_stable=len(st), n_unstable=len(un), unstable_buses=un, fail_modes=modes,
                                      spurious_clear_buses=spur)
    have = [r for r in rows if "andes_cct_s" in r]
    if have:
        ratios, tab = [], []
        for r in have:
            c = r["classical_sim_cct_s"]; a = r["andes_cct_s"]
            row = dict(bus=r["bus"], classical_cct_s=c, classical_capped=r["classical_sim_capped"], andes_cct_s=a,
                       andes_capped=r["andes_capped"], ratio=(a / c if c > 0 else None),
                       proved_b0p1_s=r["fixed"]["cert_sector_adaptive_b0.1"]["tcl"],
                       proved_b1_s=r["fixed"]["cert_sector_adaptive_b1"]["tcl"],
                       andes_over_proved_b0p1=(a / r["fixed"]["cert_sector_adaptive_b0.1"]["tcl"]),
                       non_monotone=bool(r["bisect_log"][-1][1]) if r["bisect_log"] and r["bisect_log"][-1][0] == "non_monotone" else None)
            tab.append(row)
        both_uncapped = [t["ratio"] for t in tab if not t["classical_capped"] and not t["andes_capped"]]
        out["cct_table"] = tab
        out["ratio_full_over_classical_both_uncapped"] = dict(
            n=len(both_uncapped), min=float(np.min(both_uncapped)) if both_uncapped else None,
            median=float(np.median(both_uncapped)) if both_uncapped else None,
            max=float(np.max(both_uncapped)) if both_uncapped else None)
        out["n_andes_cct_below_proved_b0p1"] = sum(t["andes_cct_s"] < t["proved_b0p1_s"] for t in tab)
        out["n_andes_cct_below_proved_b1"] = sum(t["andes_cct_s"] < t["proved_b1_s"] for t in tab)
        out["n_capped"] = dict(classical=sum(t["classical_capped"] for t in tab), andes=sum(t["andes_capped"] for t in tab))
        out["n_non_monotone"] = sum(bool(t["non_monotone"]) for t in tab)
    return out


if __name__ == "__main__":
    S = {}
    for fn in sorted(glob.glob(os.path.join(R, "cct_*.jsonl"))):
        name = os.path.basename(fn)[4:-6]
        S[name] = summarize(load(fn))
    tj = os.path.join(R, "classical_traj_compare.json")
    if os.path.exists(tj):
        S["classical_trajectory_check"] = json.load(open(tj))
    tj2 = os.path.join(R, "classical_traj_compare_stockclear.json")
    if os.path.exists(tj2):
        S["classical_trajectory_check_stock_andes_clearance"] = json.load(open(tj2))
    json.dump(S, open(os.path.join(R, "summary.json"), "w"), indent=1)
    for k, v in S.items():
        if isinstance(v, dict):
            print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "cct_table"}, default=str)[:1500])
