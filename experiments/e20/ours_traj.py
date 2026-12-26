"""E20 step 2 helper (main Python env): trajectories of OUR classical model (experiments/e16/cct_bus.py dynamics, RK4 1 ms,
rebuilt e18 network, saturating droop) for a bus fault cleared at given times, saved for comparison with ANDES.
usage: python ours_traj.py BUS TCL[,TCL...] [T_END] [nodroop]
writes results/e20/ours_traj_bus{BUS}.npz with t (s, absolute, fault at 1 s), delta (rad), omega_hz (deviation) per tcl."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e18")); sys.path.insert(0, os.path.join(ROOT, "src"))
import contingency as CT

DT = 1e-3; T_ON = 1.0


def f(X, M, Pm, F, G, coff, umax, n):
    d, w = X[:n], X[n:]
    dij = d[:, None] - d[None, :]
    Pe = (F * np.sin(dij)).sum(-1) + (G * (np.cos(dij) - np.eye(n))).sum(-1)
    return np.concatenate([2 * np.pi * w, (Pm - np.clip(coff * w, -umax, umax) - Pe) / M])


def rk4(X, *a):
    k1 = f(X, *a); k2 = f(X + DT / 2 * k1, *a); k3 = f(X + DT / 2 * k2, *a); k4 = f(X + DT * k3, *a)
    return X + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def traj(bus, tcl, t_end, droop=True):
    n = CT.N; c = CT.build({"kind": "bus_fault", "bus": bus}); fo = c["fault_on"]; pr = c["prefault"]
    coff = CT.COFF if droop else np.zeros(n)
    pre = (CT.M, pr["Pm"], pr["F"], pr["G"], coff, CT.UMAX, n); fon = (CT.M, fo["Pm"], fo["F"], fo["G"], coff, CT.UMAX, n)
    X = np.concatenate([CT.D0, np.zeros(n)]); out = [X.copy()]; ts = [0.0]
    nsteps = int(round(t_end / DT)); k_on = int(round(T_ON / DT)); k_off = int(round((T_ON + tcl) / DT))
    for k in range(nsteps):
        X = rk4(X, *(fon if k_on <= k < k_off else pre)); out.append(X.copy()); ts.append((k + 1) * DT)
    out = np.array(out)
    return np.array(ts), out[:, :n], out[:, n:]


if __name__ == "__main__":
    bus = int(sys.argv[1]); tcls = [float(x) for x in sys.argv[2].split(",")]
    t_end = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
    droop = not (len(sys.argv) > 4 and sys.argv[4] == "nodroop")
    res = {}
    for tc in tcls:
        t, d, w = traj(bus, tc, t_end, droop)
        res[f"t"] = t; res[f"delta_{tc:g}"] = d; res[f"omegahz_{tc:g}"] = w
        sp = d.max(1) - d.min(1)
        print(f"bus {bus} tcl {tc} droop {droop}: pre spread {np.degrees(sp[0]):.2f} max spread {np.degrees(sp.max()):.1f} "
              f"final |w| {np.abs(w[-1]).max():.2e}", flush=True)
    tag = "" if droop else "_nodroop"
    os.makedirs(os.path.join(ROOT, "results", "e20"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "results", "e20", f"ours_traj_bus{bus}{tag}.npz"), **res)
