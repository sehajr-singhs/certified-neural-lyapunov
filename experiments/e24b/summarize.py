"""E24b: build results/e24b/xd2.json (task 1) and results/e24b/summary.json (task 2) from the jsonl files."""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(ROOT, "results", "e24b")
TOL = 2e-3


def jl(fn):
    out = {}
    if os.path.exists(fn):
        for line in open(fn):
            r = json.loads(line); out[r["bus"] if "variant" not in r else (r["variant"], r["bus"])] = r
    return out


def xd2():
    runs = jl(os.path.join(R, "xd2_runs.jsonl"))
    runs.update(jl(os.path.join(R, "xd2_runs_pass2.jsonl")))      # pass 2: dt 1/960, 1/1920, backward Euler, dt checks
    if not runs:
        return None
    buses = sorted({b for _, b in runs}); variants = sorted({v for v, _ in runs})
    table = {}
    for (v, b), r in runs.items():
        fx = r["fixed"]; row = dict(andes_cct_s=r["andes_cct_s"], andes_capped=r["andes_capped"],
                                    non_monotone=bool(r["bisect_log"][-1][1]) if r["bisect_log"] and r["bisect_log"][-1][0] == "non_monotone" else False)
        for lab, f in fx.items():
            row[lab] = dict(tcl=f["tcl"], stable=f["stable"], fail_mode=f["fail_mode"], spurious_clear=f["spurious_clear"],
                            max_spread_deg=f["max_spread_deg"], t_reached=f["t_reached"])
        d = fx["cert_sector_adaptive_b0.1"].get("diag", {})
        row["diag_at_cert_b0.1"] = d
        if "at_first_unstable" in r:
            row["diag_at_first_unstable"] = dict(tcl=r["at_first_unstable"]["tcl"], fail_mode=r["at_first_unstable"]["fail_mode"],
                                                 **r["at_first_unstable"].get("diag", {}))
        table.setdefault(str(b), {})[v] = row
    order = ["base", "xd2_0.5", "xd2_0.6", "xd2_0.75", "xd2_0.9"]
    first_stable = {}
    for b in buses:
        s = [(v, table[str(b)][v]["cert_sector_adaptive_b0.1"]["stable"]) for v in order if v in table[str(b)]]
        first_stable[str(b)] = dict(sequence=s, first_stable=next((v for v, ok in s if ok), None),
                                    stable_for_all_from_first=None)
        fs = first_stable[str(b)]["first_stable"]
        if fs:
            i = [v for v, _ in s].index(fs); first_stable[str(b)]["stable_for_all_from_first"] = all(ok for _, ok in s[i:])
    num = {}
    for b in buses:
        base = table[str(b)]["base"]
        num[str(b)] = {v: dict(cct_s=table[str(b)][v]["andes_cct_s"],
                               cct_minus_base_ms=1e3 * (table[str(b)][v]["andes_cct_s"] - base["andes_cct_s"]),
                               stable_at_cert_b0p1=table[str(b)][v]["cert_sector_adaptive_b0.1"]["stable"],
                               stable_at_cert_b1=table[str(b)][v]["cert_sector_adaptive_b1"]["stable"],
                               spurious_at_cert_b0p1=table[str(b)][v]["cert_sector_adaptive_b0.1"]["spurious_clear"])
                       for v in ["base", "dt240", "dt480", "dt960", "dt1920", "tight", "dt480_tight", "nofix", "nofix_dt480", "beuler",
                                 "beuler_dt480", "xd2_0.5", "xd2_0.5_dt480", "xd2_0.75", "xd2_0.75_dt480"] if v in table[str(b)]}
    return dict(buses=buses, variants=variants, table=table, xd2_frac_first_stable_at_cert_b0p1=first_stable,
                numerical_checks=num)


def dtcheck():
    """Step refinement of the E24 headline: droop (K = 0) and K60 at dt 1/120 (E24 files), 1/240, 1/480."""
    z = jl(os.path.join(ROOT, "results", "e24", "cct_zero.jsonl")); w = jl(os.path.join(ROOT, "results", "e24", "cct_wa.jsonl"))
    d = {k: jl(os.path.join(R, f"dt_{k}.jsonl")) for k in ["zero_dt240", "zero_dt480", "wa_dt240", "wa_dt480"]}
    if not all(d.values()):
        return None
    per = {}
    for b in sorted(d["wa_dt480"]):
        per[str(b)] = dict(droop_cct_s={"120": z[b]["andes_cct_s"], "240": d["zero_dt240"][b]["andes_cct_s"], "480": d["zero_dt480"][b]["andes_cct_s"]},
                           k60_cct_s={"120": w[b]["andes_cct_s"], "240": d["wa_dt240"][b]["andes_cct_s"], "480": d["wa_dt480"][b]["andes_cct_s"]},
                           k60_safe_at_cert={"120": w[b]["fixed"]["wa_cert_cct"]["stable"], "240": d["wa_dt240"][b]["fixed"]["wa_cert_cct"]["stable"],
                                             "480": d["wa_dt480"][b]["fixed"]["wa_cert_cct"]["stable"]},
                           non_monotone_any=any(r[b]["bisect_log"][-1][1] for r in d.values()))
    dd = [1e3 * abs(v["droop_cct_s"][k] - v["droop_cct_s"]["120"]) for v in per.values() for k in ("240", "480")]
    dw = [1e3 * (v["k60_cct_s"][k] - v["k60_cct_s"]["120"]) for v in per.values() for k in ("240", "480")]
    return dict(buses=[int(b) for b in per], per_bus=per, droop_max_abs_change_ms=max(dd), k60_change_ms_min=min(dw),
                k60_change_ms_max=max(dw), worst_bus_38=dict(droop=per["38"]["droop_cct_s"], k60=per["38"]["k60_cct_s"]),
                safety_all_stable=all(all(v["k60_safe_at_cert"].values()) for v in per.values()))


def droop():
    z = jl(os.path.join(ROOT, "results", "e24", "cct_zero.jsonl"))
    return {b: (r["andes_cct_s"], r["andes_capped"]) for b, r in z.items()}


def pmu():
    D = droop()
    wa0 = {b: (r["andes_cct_s"], r["andes_capped"]) for b, r in jl(os.path.join(ROOT, "results", "e24", "cct_wa.jsonl")).items()}
    out = {}
    for fn in sorted(glob.glob(os.path.join(R, "pmu_*_tau*.jsonl"))):
        key = os.path.basename(fn)[4:-6]
        rows = jl(fn)
        if key.startswith("k0grid"):
            out[key] = {str(b): {lab: dict(tcl=f["tcl"], stable=f["stable"], fail_mode=f["fail_mode"])
                                 for lab, f in r["fixed"].items()} for b, r in sorted(rows.items())}
            continue
        per = {}; better = worse = tie = 0; nonmono = 0; safe = []; skew = 0.0
        for b, r in sorted(rows.items()):
            c = r.get("andes_cct_s"); cap = r.get("andes_capped")
            dc, dcap = D[b]
            fx = r["fixed"].get("cert_cct", {})
            per[str(b)] = dict(cct_s=c, capped=cap, droop_cct_s=dc, droop_capped=dcap,
                               minus_droop_ms=None if c is None else 1e3 * (c - dc),
                               e24_nopmu_k60_cct_s=wa0.get(b, (None,))[0],
                               cert_s=fx.get("tcl"), stable_at_cert=fx.get("stable"), spurious_at_cert=fx.get("spurious_clear"),
                               fail_mode_at_cert=fx.get("fail_mode"), max_abs_Ke_at_cert=fx.get("max_abs_Ke_pu"))
            if "stable" in fx:
                safe.append(fx["stable"]); skew = max(skew, fx.get("max_event_skew_s", 0.0))
            if c is not None:
                if cap and dcap: tie += 1
                elif c - dc > TOL: better += 1
                elif dc - c > TOL: worse += 1
                else: tie += 1
                lg = r["bisect_log"]
                if lg and lg[-1][0] == "non_monotone" and lg[-1][1]: nonmono += 1
        cc = [v["cct_s"] for v in per.values() if v["cct_s"] is not None]
        wb = min(per, key=lambda k: per[k]["cct_s"] if per[k]["cct_s"] is not None else 9) if cc else None
        out[key] = dict(n_buses=len(per), worst_bus=int(wb) if wb else None, worst_cct_s=per[wb]["cct_s"] if wb else None,
                        median_cct_s=float(np.median(cc)) if cc else None, n_capped=sum(bool(v["capped"]) for v in per.values()),
                        n_better_than_droop=better, n_worse_than_droop=worse, n_within_2ms_or_both_capped=tie,
                        n_non_monotone=nonmono, safety_at_cert_n_stable=int(sum(safe)), safety_at_cert_n=len(safe),
                        unsafe_buses=[int(k) for k, v in per.items() if v["stable_at_cert"] is False],
                        max_event_skew_s=skew, per_bus=per)
    dc = [v[0] for v in D.values()]
    out["_droop_e24"] = dict(worst_bus=min(D, key=lambda b: D[b][0]), worst_cct_s=min(dc), median_cct_s=float(np.median(dc)),
                             n_capped=sum(v[1] for v in D.values()))
    return out


if __name__ == "__main__":
    x = xd2()
    if x:
        json.dump(x, open(os.path.join(R, "xd2.json"), "w"), indent=1)
    s = pmu()
    s["_dt_check_e24_headline"] = dtcheck()
    json.dump(s, open(os.path.join(R, "summary.json"), "w"), indent=1)
    for k, v in s.items():
        if k == "_dt_check_e24_headline":
            print(k, {kk: vv for kk, vv in (v or {}).items() if kk != "per_bus"})
        elif not k.startswith("k0grid"):
            print(k, {kk: vv for kk, vv in v.items() if kk not in ("per_bus",)})
        else:
            print(k, v)
