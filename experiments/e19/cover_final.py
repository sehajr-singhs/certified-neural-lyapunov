"""Assemble the final E19 continuum coverage from all committed checkpoints."""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results", "e19")


def read(name):
    with open(os.path.join(RES, name)) as fh:
        return json.load(fh)


def main():
    partial = read("cover_partial.json")
    pointwise = read("cct19.json")
    old = {str(k): v for k, v in partial["buses"].items()}
    rows = []
    for bus in range(1, 40):
        key = str(bus)
        target = next(r["proved_cct_s"] for r in pointwise["rows"] if r["bus"] == bus)
        candidates = []
        if key in old:
            candidates.append((old[key]["covered_to_s"], "cover_partial.json"))
        old_cover = os.path.join(RES, "cover", f"bus_{bus:02d}.json")
        if os.path.exists(old_cover):
            candidates.append((read(os.path.join("cover", f"bus_{bus:02d}.json"))["covered_to_s"],
                               f"cover/bus_{bus:02d}.json"))
        new_cover = os.path.join(RES, "cover19b", f"bus_{bus:02d}.json")
        if os.path.exists(new_cover):
            candidates.append((read(os.path.join("cover19b", f"bus_{bus:02d}.json"))["covered_to_s"],
                               f"cover19b/bus_{bus:02d}.json"))
        if not candidates:
            raise FileNotFoundError(f"no continuum coverage for bus {bus}")
        covered, source = max(candidates, key=lambda x: x[0])
        ratio = covered / target
        rows.append(dict(bus=bus, covered_to_s=covered, pointwise_cct_s=target,
                         coverage_ratio=ratio, finished=bool(ratio >= 1.0 - 1e-12), source=source,
                         all_sources=[s for _, s in candidates]))
    ratios = np.array([r["coverage_ratio"] for r in rows], float)
    finished = sum(r["finished"] for r in rows)
    out = dict(
        method="union of cover_partial, prior cover files, and resumable cover19b checkpoints",
        rows=rows,
        summary=dict(
            n_buses_run=len(rows),
            n_buses_finished=finished,
            n_buses_not_finished=len(rows) - finished,
            median_coverage_percent=float(np.median(ratios) * 100),
            worst_ratio=float(np.min(ratios)),
            worst_coverage_percent=float(np.min(ratios) * 100),
        ),
    )
    with open(os.path.join(RES, "cover_final.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
