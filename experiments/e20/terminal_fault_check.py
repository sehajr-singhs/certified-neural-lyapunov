"""E20: physical sanity check of the two GENROU data variants at generator-terminal faults.
During a bolted fault at a generator's own terminal its electrical power is ~0, so its rotor must ACCELERATE.
Records the faulted machine's speed deviation (Hz) during the fault for the shipped xd2 (kind "full") and xd2 = 0.75 x'_d.
Writes results/e20/terminal_fault_check.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim
CASES = [(30, 0, 0.324), (33, 3, 0.15), (34, 4, 0.103), (38, 8, 0.083)]   # (bus, machine index, clearing time)
rows = []
for bus, gi, tc in CASES:
    for kind in ["full", "full_xd2"]:
        ss = sim.make(kind, bus, tc); r = sim.run(ss, t_end=1.0 + tc + 0.001, dt=1 / 120)
        on = r["t"] > 1.0; w = (r["omega"][:, gi] - 1) * 60
        k = int(np.argmin(np.abs(r["t"] - (1.0 + tc))))
        rows.append(dict(kind=kind, fault_bus=bus, machine=gi + 1, tcl=tc, speed_dev_at_clearing_hz=float(w[k]),
                         min_speed_dev_during_fault_hz=float(w[on].min()), max_speed_dev_during_fault_hz=float(w[on].max()),
                         decelerates=bool(w[k] < 0)))
        print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(os.path.join(sim.B.ROOT, "results", "e20", "terminal_fault_check.json"), "w"), indent=1)
