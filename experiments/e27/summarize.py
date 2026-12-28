"""E27: collect results/e27/*.json into results/e27/summary.json and print the tables used in RESULT.md."""
import json, os, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); R = os.path.join(ROOT, "results", "e27")
ld = lambda f: json.load(open(os.path.join(R, f))) if os.path.exists(os.path.join(R, f)) else None
S = {}
ms = lambda v: None if v is None else round(1000 * v, 1)

def merge(base, fix, key):
    """Rows of the sim-only rerun with the washout slow-tail test (results/e27/*_wofix.json) replace the washout
    controllers' simulation fields; proof fields (certificate info, proved flags) are kept from the first run."""
    if not base or not fix: return base
    old = {key(r): r for r in base["rows"]}
    for r in fix["rows"]:
        o = old.get(key(r))
        if o is None: continue
        if "ladder" in r:
            ol = {x["step_mw"]: x for x in o["ladder"]}
            for x in r["ladder"]:
                for f in ("cert", "proved", "proof_stop"):
                    if f in ol.get(x["step_mw"], {}): x[f] = ol[x["step_mw"]][f]
            proved = [x["step_mw"] for x in r["ladder"] if x.get("proved")]; r["max_proved_step_mw"] = max(proved) if proved else 0.0
        else:
            r["cert"] = o.get("cert", r.get("cert"))
        r["rerun"] = "sim-only rerun with the slow-tail test"
        base["rows"][base["rows"].index(o)] = r
    return base


n1 = merge(ld("n1.json"), ld("n1_wofix.json"), lambda r: (r["index"], r["ctrl"]))
if n1:
    tab = {}
    for r in n1["rows"]:
        t = tab.setdefault(r["index"], dict(label=r["label"], e18_droop_sim_ms=ms(r["e18_droop_sim_cct_s"])))
        t[r["ctrl"]] = dict(sim_ms=ms(r["sim_cct_s_d0"]), sim_100ms_latency_ms=ms(r.get("sim_cct_s_d100")), cert_ms=ms(r.get("cert_cct_s")),
                            cert_by_beta_ms=[ms(v) for v in r.get("cert_cct_by_beta_s", [])], cert_info=r["cert"])
    old = {}
    for f in glob.glob(os.path.join(ROOT, "results", "e16", "cct_lines_b0.1_*.json")):
        for r in json.load(open(f))["rows"]: old[r["index"]] = ms(r.get("cert_cct_s"))
    for i, t in tab.items(): t["e16_droop_cert_b0.1_ms"] = old.get(i)
    ctrls = n1["ctrls"]; agg = {}
    for c in ctrls:
        sim = [tab[i][c]["sim_ms"] for i in tab if c in tab[i]]; cert = [tab[i][c]["cert_ms"] for i in tab if c in tab[i]]
        lat = [tab[i][c]["sim_100ms_latency_ms"] for i in tab if c in tab[i] and tab[i][c]["sim_100ms_latency_ms"] is not None]
        agg[c] = dict(worst_sim_ms=min(sim), median_sim_ms=float(np.median(sim)), worst_cert_ms=(min(v for v in cert if v is not None) if any(v is not None for v in cert) else None),
                      median_cert_ms=(float(np.median([v for v in cert if v is not None])) if any(v is not None for v in cert) else None),
                      n_cert_none=sum(v is None for v in cert), worst_sim_100ms_ms=(min(lat) if lat else None))
        if c != "droop" and "droop" in ctrls:
            d = [tab[i][c]["sim_ms"] - tab[i]["droop"]["sim_ms"] for i in tab]
            agg[c].update(sim_better=sum(x > 2 for x in d), sim_worse=sum(x < -2 for x in d))
            if lat:
                d2 = [tab[i][c]["sim_100ms_latency_ms"] - tab[i]["droop"]["sim_ms"] for i in tab]
                agg[c].update(sim100_better=sum(x > 2 for x in d2), sim100_worse=sum(x < -2 for x in d2))
    S["n1"] = dict(source="results/e27/n1.json (washout rows: n1_wofix.json)", per_contingency=tab, aggregate=agg)

kp = merge(ld("kappa.json"), ld("kappa_wofix.json"), lambda r: (r["bus"], r["ctrl"]))
if kp:
    rows = kp["rows"]; ctrls = kp["ctrls"]; agg = {}
    by = {(r["bus"], r["ctrl"]): r for r in rows}
    for c in ctrls:
        rr = [r for r in rows if r["ctrl"] == c]; sim = [r["sim_cct_s_d0"] for r in rr]
        cert = [r["cert_cct_s"] for r in rr if r.get("cert_cct_s") is not None]
        lat = [r["sim_cct_s_d100"] for r in rr if "sim_cct_s_d100" in r]
        agg[c] = dict(worst_sim_ms=ms(min(sim)), median_sim_ms=ms(float(np.median(sim))), n_capped=sum(r["capped_d0"] for r in rr),
                      worst_cert_ms=(ms(min(cert)) if cert else None), median_cert_ms=(ms(float(np.median(cert))) if cert else None),
                      worst_sim_100ms_ms=(ms(min(lat)) if lat else None), median_sim_100ms_ms=(ms(float(np.median(lat))) if lat else None), cert=kp["certs"].get(c))
        if c != "droop" and "droop" in ctrls:
            d = [by[(b, c)]["sim_cct_s_d0"] - by[(b, "droop")]["sim_cct_s_d0"] for b in range(1, 40) if (b, c) in by and (b, "droop") in by]
            agg[c].update(sim_better=sum(x > 0.002 for x in d), sim_worse=sum(x < -0.002 for x in d))
            if lat:
                d2 = [by[(b, c)]["sim_cct_s_d100"] - by[(b, "droop")]["sim_cct_s_d0"] for b in range(1, 40) if (b, c) in by and "sim_cct_s_d100" in by[(b, c)]]
                agg[c].update(sim100_better=sum(x > 0.002 for x in d2), sim100_worse=sum(x < -0.002 for x in d2))
    old = json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus_k0.7.json")))
    S["kappa0.7"] = dict(source="results/e27/kappa.json (washout rows: kappa_wofix.json)", aggregate=agg, per_bus={f"{b}": {c: by.get((b, c)) for c in ctrls} for b in range(1, 40)},
                         e16_droop_k07=dict(source="results/e16/cct_bus_k0.7.json (robust certificate for kappa in [0.7, 1.3])",
                                             worst_sim_ms=ms(min(r["sim_cct_s"] for r in old["rows"])), worst_cert_ms=ms(old["summary"]["robustM_b0.1_k0.7-1.3_P"]["min_cert_s"])))

lo = merge(ld("load.json"), ld("load_wofix.json"), lambda r: (r["bus"], r["ctrl"]))
if lo:
    agg = {}; per = {}
    for r in lo["rows"]:
        c = r["ctrl"]; a = agg.setdefault(c, {})
        per.setdefault(str(r["bus"]), {})[c] = dict(max_proved_mw=r["max_proved_step_mw"], ladder=r["ladder"])
        for x in r["ladder"]:
            s_ = a.setdefault(f"{x['step_mw']:g}", dict(n=0, proved=0, survives_d0=0, survives_d100=0, no_eq=0, proof_attempted=0))
            s_["n"] += 1
            if x.get("status") == "no post-step equilibrium": s_["no_eq"] += 1; continue
            s_["proof_attempted"] += "cert" in x; s_["proved"] += bool(x.get("proved")); s_["survives_d0"] += bool(x.get("sim_survives_d0"))
            if "sim_survives_d100" in x: s_["survives_d100"] += bool(x["sim_survives_d100"])
            else: s_["survives_d100"] = None          # droop and K60: not simulated with latency
    for c in agg:
        mp = [per[b][c]["max_proved_mw"] for b in per if c in per[b]]
        agg[c]["max_proved_step_mw_min_over_buses"] = min(mp); agg[c]["max_proved_step_mw_per_bus"] = {b: per[b][c]["max_proved_mw"] for b in per if c in per[b]}
    S["load_steps"] = dict(source="results/e27/load.json (washout rows: load_wofix.json); proofs attempted for droop, wa_wo, wa_ref only", note="proved = proof attempted only up to the first unproved step per bus; survives counts are over the 16 buses",
                           aggregate=agg, e16_droop=dict(source="results/e16/load_step_droop_b0.1_3-4-...-29.json", max_proved_mw_all_buses=300.0))

g = ld("res_gamma.json"); tr = ld("res27_train.json"); evs = [ld("res27_eval_main.json"), ld("res27_eval_drop.json")]
if g:
    res = dict(gamma=g, train=(dict(gamma=tr["gamma"], epochs=tr["epochs"], n_states=tr["n_states"], final=tr["log"][-1]) if tr else None))
    rows = [r for e in evs if e for r in e["rows"]]
    if rows:
        key = lambda r: (r["kind"], json.dumps(r["arg"]), json.dumps(r["drop"]))
        K_ = {key(r): r for r in rows if r["variant"] == "K"}; P_ = {key(r): r for r in rows if r["variant"] == "K+phi"}
        out = {}
        for kk in sorted(set(K_) & set(P_)):
            a, b = K_[kk], P_[kk]; grp = kk[0] + ("_drop" + kk[2] if kk[2] != "[]" else "")
            o = out.setdefault(grp, dict(n=0, better=0, worse=0, deltas_ms=[], K_vals=[], phi_vals=[]))
            o["n"] += 1
            if "sim_cct_s" in a:
                d = round(1000 * (b["sim_cct_s"] - a["sim_cct_s"]), 1); o["deltas_ms"].append(d); o["K_vals"].append(a["sim_cct_s"]); o["phi_vals"].append(b["sim_cct_s"])
                o["better"] += d > 0.5; o["worse"] += d < -0.5
            else:
                o["K_vals"].append(a["survives"]); o["phi_vals"].append(b["survives"]); o["better"] += bool(b["survives"]) and not a["survives"]; o["worse"] += bool(a["survives"]) and not b["survives"]
        for o in out.values():
            if o["deltas_ms"]:
                o.update(max_gain_ms=max(o["deltas_ms"]), max_loss_ms=min(o["deltas_ms"]), worst_K_ms=ms(min(o["K_vals"])), worst_phi_ms=ms(min(o["phi_vals"])))
        res["eval"] = out
        dg = next((e for e in evs if e and "dropout_gain_needed" in e), None)
        if dg: res["dropout_gain_needed"] = dg["dropout_gain_needed"]
    S["residual"] = res

json.dump(S, open(os.path.join(R, "summary.json"), "w"), indent=1, default=float)
for kk, v in S.items():
    print("==", kk); print(json.dumps(v.get("aggregate", v.get("eval", v)), indent=1, default=float)[:6000])
