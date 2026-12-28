"""E24: summarize results/e24/cct_*.jsonl into results/e24/summary.json. Every number is computed from the jsonl files
written by run_e24.py and from the E20/E22 result files named below; nothing is typed in by hand."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(ROOT, "results", "e24")


def load(fn):
    recs = {}
    if os.path.exists(fn):
        for line in open(fn):
            if line.strip():
                r = json.loads(line); recs[r["bus"]] = r
    return recs


def stats(v):
    return dict(n=len(v), min=float(np.min(v)), median=float(np.median(v)), max=float(np.max(v))) if v else None


def nonmono(r):
    lg = r.get("bisect_log") or []
    return bool(lg[-1][1]) if lg and lg[-1][0] == "non_monotone" else None


if __name__ == "__main__":
    wa = load(os.path.join(R, "cct_wa.jsonl")); zero = load(os.path.join(R, "cct_zero.jsonl"))
    cls = load(os.path.join(R, "cct_wa_cls_settle.jsonl"))
    e20 = {t["bus"]: t for t in json.load(open(os.path.join(ROOT, "results", "e20", "summary.json")))["droop"]["cct_table"]}
    c0 = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e22", "cct_wa_k0_d0.5_w4.json")))["rows"]}
    c60 = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e22", "cct_wa_k60_d0.5_w4.json")))["rows"]}
    S = dict(sources=dict(wa="results/e24/cct_wa.jsonl", zero="results/e24/cct_zero.jsonl",
                          classical_check="results/e24/cct_wa_cls_settle.jsonl", e20_droop="results/e20/summary.json[droop]",
                          classical_droop="results/e22/cct_wa_k0_d0.5_w4.json", classical_wa="results/e22/cct_wa_k60_d0.5_w4.json"))
    # 1. K = 0 reproduces E20 droop job
    rep = []
    for b in sorted(zero):
        if b in e20 and "andes_cct_s" in zero[b]:
            rep.append(dict(bus=b, e24_zero_cct_s=zero[b]["andes_cct_s"], e20_droop_cct_s=e20[b]["andes_cct_s"],
                            abs_diff_s=abs(zero[b]["andes_cct_s"] - e20[b]["andes_cct_s"])))
    S["k0_reproduces_e20"] = dict(n=len(rep), max_abs_diff_s=max([r["abs_diff_s"] for r in rep]) if rep else None,
                                  within_2ms=sum(r["abs_diff_s"] <= 2e-3 + 1e-9 for r in rep), rows=rep)
    # 2. classical-replica implementation check (settle-only criterion, as cct_wa.py)
    S["classical_replica_check"] = [dict(bus=b, andes_classical_wa_cct_s=cls[b].get("andes_cct_s"),
                                         andes_capped=cls[b].get("andes_capped"), e22_classical_wa_cct_s=c60[b]["sim_cct_s"],
                                         e22_capped=c60[b]["sim_capped"]) for b in sorted(cls)]
    # 3. table
    tab = []
    for b in sorted(set(wa) | set(zero)):
        w, z = wa.get(b, {}), zero.get(b, {})
        row = dict(bus=b, classical_droop_cct_s=c0[b]["sim_cct_s"], classical_droop_capped=c0[b]["sim_capped"],
                   classical_wa_cct_s=c60[b]["sim_cct_s"], classical_wa_capped=c60[b]["sim_capped"],
                   andes_droop_cct_s=z.get("andes_cct_s"), andes_droop_capped=z.get("andes_capped"),
                   andes_wa_cct_s=w.get("andes_cct_s"), andes_wa_capped=w.get("andes_capped"),
                   wa_cert_cct_s=c60[b]["cert_cct_s"],
                   wa_stable_at_cert=w.get("fixed", {}).get("wa_cert_cct", {}).get("stable"),
                   wa_fail_mode_at_cert=w.get("fixed", {}).get("wa_cert_cct", {}).get("fail_mode"),
                   wa_spurious_clear_at_cert=w.get("fixed", {}).get("wa_cert_cct", {}).get("spurious_clear"),
                   non_monotone_droop=nonmono(z) if z else None, non_monotone_wa=nonmono(w) if w else None)
        if row["andes_droop_cct_s"] is not None and row["andes_wa_cct_s"] is not None:
            row["andes_wa_minus_droop_s"] = row["andes_wa_cct_s"] - row["andes_droop_cct_s"]
        tab.append(row)
    S["cct_table"] = tab
    both = [r for r in tab if r.get("andes_wa_minus_droop_s") is not None]
    S["paired_buses"] = len(both)
    S["andes_droop"] = stats([r["andes_droop_cct_s"] for r in both])
    S["andes_wa"] = stats([r["andes_wa_cct_s"] for r in both])
    S["classical_droop_same_buses"] = stats([r["classical_droop_cct_s"] for r in both])
    S["classical_wa_same_buses"] = stats([r["classical_wa_cct_s"] for r in both])
    for nm, key in [("andes_droop", "andes_droop_cct_s"), ("andes_wa", "andes_wa_cct_s")]:
        if both:
            m = min(both, key=lambda r: r[key]); S[nm]["worst_bus"] = m["bus"]
    d = [r["andes_wa_minus_droop_s"] for r in both]
    S["wa_minus_droop"] = dict(n_better=sum(x > 2e-3 for x in d), n_worse=sum(x < -2e-3 for x in d),
                               n_within_tol=sum(abs(x) <= 2e-3 for x in d), stats=stats(d))
    gains = {}
    for lab, a, b in [("andes", "andes_droop", "andes_wa"), ("classical", "classical_droop_same_buses", "classical_wa_same_buses")]:
        for q in ("min", "median"):
            x, y = S[a][q], S[b][q]
            gains[f"{lab}_{q}_gain_s"] = y - x; gains[f"{lab}_{q}_gain_rel"] = (y - x) / x
    S["gain_worst_and_median"] = gains
    unc = [r for r in both if not r["andes_droop_capped"] and not r["andes_wa_capped"]]
    S["andes_both_uncapped"] = dict(n=len(unc), droop=stats([r["andes_droop_cct_s"] for r in unc]),
                                    wa=stats([r["andes_wa_cct_s"] for r in unc]),
                                    gain=stats([r["andes_wa_minus_droop_s"] for r in unc]))
    S["full_over_classical_wa_ratio_both_uncapped"] = stats([r["andes_wa_cct_s"] / r["classical_wa_cct_s"] for r in both
                                                             if not r["andes_wa_capped"] and not r["classical_wa_capped"]])
    S["full_over_classical_droop_ratio_both_uncapped"] = stats([r["andes_droop_cct_s"] / r["classical_droop_cct_s"] for r in both
                                                                if not r["andes_droop_capped"] and not r["classical_droop_capped"]])
    S["andes_wa_over_cert_uncapped"] = stats([r["andes_wa_cct_s"] / r["wa_cert_cct_s"] for r in both if not r["andes_wa_capped"]])
    S["n_capped"] = dict(andes_droop=sum(bool(r["andes_droop_capped"]) for r in both),
                         andes_wa=sum(bool(r["andes_wa_capped"]) for r in both))
    saf = [r for r in tab if r["wa_stable_at_cert"] is not None]
    S["safety_at_wa_cert_cct"] = dict(n_runs=len(saf), n_stable=sum(r["wa_stable_at_cert"] for r in saf),
                                      unstable_buses=[r["bus"] for r in saf if not r["wa_stable_at_cert"]],
                                      spurious_clear_buses=[r["bus"] for r in saf if r["wa_spurious_clear_at_cert"]])
    S["n_non_monotone"] = dict(droop=sum(bool(r["non_monotone_droop"]) for r in tab),
                               wa=sum(bool(r["non_monotone_wa"]) for r in tab))
    # saturation / signal size diagnostics at the certified clearing time
    sat = [wa[b]["fixed"]["wa_cert_cct"] for b in sorted(wa) if "stable" in wa[b]["fixed"].get("wa_cert_cct", {})]
    S["wa_diag_at_cert"] = dict(max_abs_Ke_pu=stats([s["max_abs_Ke_pu"] for s in sat]),
                                steps_with_any_total_saturation=stats([s["n_steps_total_sat"] for s in sat]),
                                n_updates=stats([s["n_updates"] for s in sat]))
    json.dump(S, open(os.path.join(R, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in S.items() if k not in ("cct_table", "sources")}, indent=1, default=str)[:4000])
    for r in tab:
        print(r["bus"], r["classical_droop_cct_s"], r["classical_wa_cct_s"], r["andes_droop_cct_s"], r["andes_wa_cct_s"],
              r["wa_cert_cct_s"], r["wa_stable_at_cert"])
