"""E13 probe: does the ROA (sublevel-set) formulation rescue the rungs where box-wide decrease failed?

Every rung so far trained and verified Prop 2 (the decrease condition) over the WHOLE centered box. A Lyapunov
proof does not need that. It needs, for some level rho:
  (i)  the sublevel set {x in box : V(x) < rho} (component containing x*) stays inside the box:
       rho <= min of V over the box boundary  (call it c_out), and
  (ii) Prop 2 holds wherever V(x) < rho.
Then every state in that sublevel set is certified to converge. The genuine 6-D counterexamples found by E12 only
rule out a certificate if they sit at LOW V. This probe estimates, for each trained 6-D checkpoint,
  v_viol = lowest V among genuine Prop-2 violations (float64-confirmed), found by dense grid + PGD that
           minimizes V + lam * relu(F) (pushes toward low-V points that still violate),
  c_out  = lowest V on the box boundary (dense face grids + PGD on faces),
  rho_hat = min(v_viol, c_out), and the share of the box inside {V < rho_hat}.
This is a SEARCH, not a certificate: rho_hat is an optimistic estimate (a sound rho can only be lower). If rho_hat is
meaningfully above 0, the next step is the sound check "V(x) >= rho OR F(x) >= 0" over the box with the verifier.
"""
import os, sys, json, time, copy, glob
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e12"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from data import load_system
from graphs import LyapunovCondition
from controller import LinearDroop
from slice import SliceSpec
from e12_relaxed import build_V

F64_TOL = -1e-9
torch.set_num_threads(max(1, os.cpu_count() - 2))


def grid(sp, xstar, half, m):
    axes = [np.linspace(xstar[0, d].item() - half[k], xstar[0, d].item() + half[k], m) for k, d in enumerate(sp.active_dims)]
    mesh = np.meshgrid(*axes, indexing="ij")
    X = xstar.repeat(mesh[0].size, 1).clone()
    for j, d in enumerate(sp.active_dims):
        X[:, d] = torch.tensor(mesh[j].reshape(-1), dtype=torch.float32)
    return X


def face_points(sp, xstar, half, m):
    """Dense grid on every face of the box (one active coordinate pinned at +/- half)."""
    out = []
    k = len(sp.active_dims)
    for f in range(k):
        for sgn in (-1, 1):
            axes = []
            for j, d in enumerate(sp.active_dims):
                c = xstar[0, d].item()
                axes.append(np.array([c + sgn * half[j]]) if j == f else np.linspace(c - half[j], c + half[j], m))
            mesh = np.meshgrid(*axes, indexing="ij")
            X = xstar.repeat(mesh[0].size, 1).clone()
            for j, d in enumerate(sp.active_dims):
                X[:, d] = torch.tensor(mesh[j].reshape(-1), dtype=torch.float32)
            out.append(X)
    return torch.cat(out)


def pgd(obj, xL, xU, starts, steps, lr, seed, face=None):
    g = torch.Generator().manual_seed(seed)
    x = xL + (xU - xL) * torch.rand((starts, xL.shape[1]), generator=g)
    if face is not None:                       # pin one coordinate per start to a face
        d, val = face
        x[:, d] = val
    x.requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad(); obj(x).sum().backward(); opt.step()
        with torch.no_grad():
            x.clamp_(xL.expand_as(x), xU.expand_as(x))
            if face is not None:
                x[:, face[0]] = face[1]
    return x.detach()


def probe(s, ckpt, info_path, variant, buses, seed):
    xstar = torch.tensor(np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy")), dtype=torch.float32).reshape(1, -1)
    info = json.load(open(info_path))
    half, beta = info["half_widths"], float(info["beta_train"])
    V = build_V(s, xstar, variant); V.load_state_dict(torch.load(ckpt)); V.eval()
    sp = SliceSpec(s, buses)
    F = LyapunovCondition(s, V, LinearDroop(s), mode="prop2", x_star=xstar, beta=beta)
    F64 = copy.deepcopy(F).double(); V64 = copy.deepcopy(V).double()
    Vfun = lambda X: V(X).reshape(-1)
    xL, xU = sp.box(xstar, [-h for h in half], half)
    v0 = float(Vfun(xstar))
    t0 = time.time()

    # ---- c_out: lowest V on the boundary
    Fp = face_points(sp, xstar, half, 7)
    with torch.no_grad():
        c_out = float(Vfun(Fp).min())
    for j, d in enumerate(sp.active_dims):
        for sgn in (-1, 1):
            val = xstar[0, d].item() + sgn * half[j]
            xs = pgd(lambda X: V(X).reshape(-1), xL, xU, 256, 120, 0.01, seed + 7 * j + (sgn > 0), face=(d, val))
            with torch.no_grad():
                c_out = min(c_out, float(Vfun(xs).min()))

    # ---- violations: dense grid and penalty PGD toward low-V violating states
    cand = []
    X = grid(sp, xstar, half, 11)
    with torch.no_grad():
        f = F(X).reshape(-1)
    cand.append(X[f < 0])
    lam = 50.0
    obj = lambda Z: V(Z).reshape(-1) + lam * torch.relu(F(Z).reshape(-1) + 1e-4)
    for r in range(4):
        xs = pgd(obj, xL, xU, 2048, 200, 0.01, seed + 100 + r)
        cand.append(xs)
    xs = pgd(lambda Z: F(Z).reshape(-1), xL, xU, 2048, 150, 0.02, seed + 200)   # plain most-negative-F search
    cand.append(xs)
    C = torch.cat(cand)
    with torch.no_grad():
        f64 = F64(C.double()).reshape(-1)
        v64 = V64(C.double()).reshape(-1)
    viol = f64 < F64_TOL
    n_viol = int(viol.sum())
    v_viol = float(v64[viol].min()) if n_viol else None
    worst = C[viol][int(torch.argmin(v64[viol]))] if n_viol else None
    rho_hat = min(c_out, v_viol) if v_viol is not None else c_out
    with torch.no_grad():
        frac_in = float((Vfun(X) < rho_hat).float().mean())
    rec = dict(variant=variant, seed=seed, buses=buses, V_at_xstar=v0, c_out=c_out, n_genuine_violations_found=n_viol,
               v_viol_min=v_viol, rho_hat=rho_hat, rho_over_c_out=(rho_hat / c_out if c_out > 0 else None),
               box_share_inside_rho_hat=frac_in,
               lowest_V_violation_state=([round(float(worst[d]), 5) for d in sp.active_dims] if worst is not None else None),
               lowest_V_violation_dist_frac=(float(max(abs(float(worst[d]) - xstar[0, d].item()) / half[k] for k, d in enumerate(sp.active_dims))) if worst is not None else None),
               seconds=round(time.time() - t0, 1))
    print(json.dumps(rec), flush=True)
    return rec


if __name__ == "__main__":
    s = load_system()
    base = os.path.join(ROOT, "kaggle_out")
    runs = []
    for k in range(5):
        d = os.path.join(base, "watch", f"e12-metric-6dfull-c1-s{k}", "results", "e12")
        runs.append(("metric", k, os.path.join(d, f"lyap_e12_metric_6d_seed{k}.pt"), os.path.join(d, f"_e12_traininfo_metric_6d_seed{k}.json")))
    # final cui1 checkpoints are the last chain round: c3 for seed 0, c2 for seeds 1-4 (round-1 files are NOT final)
    cui1_final = {0: "e12-cui1-6dfull-c3-s0", 1: "e12-cui1-6dfull-c2-s1", 2: "e12-cui1-6dfull-c2-s2",
                  3: "e12-cui1-6dfull-c2-s3", 4: "e12-cui1-6dfull-c2-s4"}
    for k in range(5):
        d = os.path.join(base, "watch", cui1_final[k], "results", "e12")
        runs.append(("cui1", k, os.path.join(d, f"lyap_e12_cui1_6d_seed{k}.pt"), os.path.join(d, f"_e12_traininfo_cui1_6d_seed{k}.json")))
    only = os.environ.get("E13_ONLY")
    out = []
    for variant, k, ck, inf in runs:
        if only and f"{variant}{k}" not in only.split(","):
            continue
        if not (os.path.exists(ck) and os.path.exists(inf)):
            print(json.dumps(dict(variant=variant, seed=k, missing=[p for p in (ck, inf) if not os.path.exists(p)])), flush=True)
            continue
        out.append(probe(s, ck, inf, variant, [4, 5, 9], k))
    os.makedirs(os.path.join(ROOT, "results", "e13"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "e13", "rho_probe_6d.json"), "w"), indent=1)
