"""E20 step 2a (ANDES env): trajectory-level check of the ANDES GENCLS replica against our classical model.
Needs results/e20/ours_traj_bus{B}[_nodroop].npz from ours_traj.py (main env). For each case, runs ANDES to T_CMP and
reports the max error of the relative rotor angles delta_i - delta_1 (deg) and of the speeds (Hz), on ANDES's time grid,
plus the minimum bus voltage right after clearance. With E20_NOFIX=1 the stock ANDES clearance is used.
usage: python step2_traj.py OUTNAME DT T_CMP BUS:TCL:DROOP [...]   (DROOP = 1 or 0; T1 = 5 ms lag when 1)"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim
out_name, dt, t_cmp = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
rows = []
for spec in sys.argv[4:]:
    bus, tcl, dr = spec.split(":"); bus = int(bus); tcl = float(tcl); dr = dr == "1"
    o = np.load(os.path.join(sim.B.ROOT, "results", "e20", f"ours_traj_bus{bus}{'' if dr else '_nodroop'}.npz"))
    droop = sim.droop_spec("classical", 0.005) if dr else None
    ss = sim.make("classical", bus, tcl, droop); r = sim.run(ss, t_end=t_cmp, dt=dt)
    ss_t = r["t"]; dO = np.array([np.interp(ss_t, o["t"], o[f"delta_{tcl:g}"][:, i]) for i in range(10)]).T
    wO = np.array([np.interp(ss_t, o["t"], o[f"omegahz_{tcl:g}"][:, i]) for i in range(10)]).T
    rel = lambda D: D[:, 1:] - D[:, :1]
    ea = np.degrees(np.abs(rel(r["delta"]) - rel(dO))).max(1); ew = np.abs((r["omega"] - 1) * 60 - wO).max(1)
    fon = ss_t <= 1.0 + tcl
    rows.append(dict(bus=bus, tcl=tcl, droop=dr, dt=dt, t_cmp=t_cmp, nofix=os.environ.get("E20_NOFIX", "0") == "1",
                     max_relangle_err_deg_faulton=float(ea[fon].max()), max_relangle_err_deg=float(ea.max()),
                     max_speed_err_hz=float(ew.max()), andes_max_spread_deg=float(np.degrees((r["delta"].max(1) - r["delta"].min(1)).max())),
                     ours_max_spread_deg=float(np.degrees((dO.max(1) - dO.min(1)).max())),
                     min_bus_v_after_clear=r["v_faultbus_post"]))
    print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(os.path.join(sim.B.ROOT, "results", "e20", out_name), "w"), indent=1)
