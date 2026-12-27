"""E19: rebuild results from the stdout of cct19.py / cover19.py runs when the run's own JSON files are not
retrievable yet (Kaggle only returns /kaggle/working at the END of a session, and cnl-e19-cct-3/4 continue with the
long continuum-coverage phase after their point proofs finished). Every number comes from a line the run printed:
  cct19 prints one JSON per proof attempt:  "<bus> {"proved": ..., "m": ..., ...}"
  cover19 prints one JSON per window:       "<bus> {"t_a": ..., "d": ..., "proved": ...}"
Lines interleaved by parallel workers do not parse as JSON and are skipped.

usage: python from_log.py <log> [<log> ...]
  writes results/e19/bus/bus_XX.json (only for buses with no JSON yet, tagged source=stdout) and
  results/e19/cover_partial.json (for every bus with windows: covered_to_s = end of the contiguous run of proved
  windows that starts at the first window; cover19 starts the first window exactly at t_in, the end of the stretch
  where every fault-on a priori box is already inside S, so [0, covered_to_s] is covered; marked partial if the run
  had not finished).
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
BUSDIR = os.path.join(ROOT, "results", "e19", "bus")
pat = re.compile(r'(?:^|"data":")(\d{1,2}) (\{.*?\})\s*(?:\\n)?(?:"\}|$)')


def lines(fn):
    for raw in open(fn, encoding="utf8", errors="ignore"):
        raw = raw.rstrip("\n")
        m = re.match(r'^(\d{1,2}) (\{.*\})\s*$', raw)
        if m:
            yield int(m.group(1)), m.group(2)


def main(logs):
    e16 = {r["bus"]: r for r in json.load(open(os.path.join(ROOT, "results", "e16", "cct_bus.json")))["rows"]}
    att, win = {}, {}
    for fn in logs:
        for b, s in lines(fn):
            try: d = json.loads(s)
            except Exception: continue
            if "m" in d and "proved" in d: att.setdefault(b, []).append(d)
            elif "t_a" in d: win.setdefault(b, []).append(d)
    made = []
    for b, A in att.items():
        fn = os.path.join(BUSDIR, f"bus_{b:02d}.json")
        if os.path.exists(fn): continue
        sim = e16[b]["sim_cct_s"]; cap = e16[b]["sim_capped"]
        pr = [a["m"] for a in A if a["proved"]]; un = [a["m"] for a in A if not a["proved"]]
        lo = max(pr) if pr else 0; hi = min([m for m in un if m > lo], default=None)
        best = next(a for a in A if a["m"] == lo and a["proved"]) if pr else None
        json.dump(dict(bus=b, sim_cct_s=sim, sim_capped=cap, proved_cct_s=lo / 1024,
                       first_unproved_s=(hi / 1024 if hi is not None else None), ratio=(lo / 1024) / sim, best=best,
                       attempts=A, source="rebuilt from cct19.py stdout (experiments/e19/from_log.py)",
                       seconds=None), open(fn, "w"), indent=1)
        made.append(b)
    cov = {}
    for b, W in win.items():
        W = sorted(W, key=lambda w: (w["t_a"], -w["d"]))
        t0 = W[0]["t_a"]; end = t0
        proved = sorted((w["t_a"], w["t_a"] + w["d"]) for w in W if w["proved"])
        for a, e in proved:
            if abs(a - end) < 1e-12: end = e
        cov[b] = dict(t_in_s=t0, covered_to_s=end, n_windows=len(W), n_proved=len(proved),
                      min_window_s=min(w["d"] for w in W if w["proved"]) if proved else None)
    out = os.path.join(ROOT, "results", "e19", "cover_partial.json")
    json.dump(dict(logs=[os.path.basename(f) for f in logs], buses=cov), open(out, "w"), indent=1)
    print("rebuilt bus JSONs:", made); print(json.dumps(cov, indent=0))


if __name__ == "__main__":
    main(sys.argv[1:])
