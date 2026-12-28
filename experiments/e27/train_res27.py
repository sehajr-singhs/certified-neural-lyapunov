"""E27 task 4: certified neural residual on the washout wide-area controller, trained where linear K is weakest.

Controller: u = sat(c w + y - z), y = K e_m + phi(e_m), z' = (y - z) / Tw (wcert.py). phi = gamma (N(e) - N(0)) / Lip(N),
N a tanh MLP, Lip(N) = product of the layers' spectral norms (exact SVD every step), so ||phi(e)|| <= gamma ||e|| for every
e. gamma is the largest interval-proved cone gain of THIS K with the washout (wcert.gamma_bisect), computed here on the
nominal and kappa = 0.7 certificates; training uses the smaller one.
Hard training states: kappa 0.7 bus faults and the 10 N-1 trips cleared near the linear controller's simulated CCT,
1000 / 1500 MW load steps at the 16 load-step buses, each with a random PMU dropout (1 to 3 machines, prob 0.5).
Loss: mean over a 3 s rollout of the deviation from each case's own post-event equilibrium (+ divergence clamp).
Env: E27_EPOCHS, E27_HID, E27_GAMMA (skip the bisection), E27_CCT_KAPPA, E27_CCT_N1 (result JSONs with wa_wo CCTs).
"""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
import lure_q as L, contingency as CT
import wsim as S
torch.set_default_dtype(torch.float64)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
R27 = os.path.join(ROOT, "results", "e27"); n, k = L.n, L.k
KWA = os.environ.get("E27_KWA", os.path.join(R27, "kn24_kaggle", "wn_kn24_q0.02_K.npy")); K = np.load(KWA)
TW = float(os.environ.get("E27_TW", "5")); EPOCHS = int(os.environ.get("E27_EPOCHS", "150")); HID = int(os.environ.get("E27_HID", "64"))
DT = 2e-3; ROLL = float(os.environ.get("E27_ROLL", "3.0"))
REF = (S.D_BASE, S.OM_BASE)


def compute_gamma():
    import wcert as W
    out = {}
    for name, kap in (("nominal", 1.0), ("kappa0.7", 0.7)):
        W.set_system(kappa=kap); r = W.adaptive(K, TW, beta=0.02, iters=int(os.environ.get("E27_IT", "6")))
        if r is None: out[name] = dict(gamma=0.0, note="no base certificate"); continue
        g, sol, log = W.gamma_bisect(r["dm"], r["Wv"], K, TW, 0.02, r["P"], gmax=float(os.environ.get("E27_GMAX", "4")), it=int(os.environ.get("E27_GIT", "8")))
        out[name] = dict(gamma=g, base_logdet_e=r["logdet"], log=log)
        if sol is not None: np.save(os.path.join(R27, "P", f"gamma_{name}_P.npy"), sol["P"])
    W.set_system()
    return out


class Residual(nn.Module):
    def __init__(self, gamma):
        super().__init__(); self.gamma = gamma
        self.l1, self.l2, self.l3 = nn.Linear(k, HID), nn.Linear(HID, HID), nn.Linear(HID, n)
        nn.init.normal_(self.l3.weight, std=1e-2); nn.init.zeros_(self.l3.bias)
    def lip(self):
        return torch.linalg.matrix_norm(self.l1.weight, 2) * torch.linalg.matrix_norm(self.l2.weight, 2) * torch.linalg.matrix_norm(self.l3.weight, 2)
    def raw(self, e): return self.l3(torch.tanh(self.l2(torch.tanh(self.l1(e)))))
    def forward(self, e):
        z = self.raw(e) - self.raw(torch.zeros(1, k, device=e.device)); return self.gamma * z / torch.clamp(self.lip(), min=1e-12)


def numpy_phi(net):
    W = [getattr(net, f"l{i}").weight.detach().cpu().double().numpy() for i in (1, 2, 3)]
    b = [getattr(net, f"l{i}").bias.detach().cpu().double().numpy() for i in (1, 2, 3)]
    lip = float(np.prod([np.linalg.svd(w, compute_uv=False)[0] for w in W]))
    raw = lambda E: np.tanh(np.tanh(E @ W[0].T + b[0]) @ W[1].T + b[1]) @ W[2].T + b[2]
    z0 = raw(np.zeros((1, k)))
    return lambda E: net.gamma * (raw(E) - z0) / lip, lip


def scenarios():
    """List of dicts: initial X (2n), z (n), post (Pm, F, G, M), post eq (delta, om0), dropout mask (k)."""
    out = []
    ck = json.load(open(os.environ["E27_CCT_KAPPA"])) if os.environ.get("E27_CCT_KAPPA") else None
    cn = json.load(open(os.environ["E27_CCT_N1"])) if os.environ.get("E27_CCT_N1") else None
    def clear_states(fs, tcs):
        c = S.Ctrl(K, TW); X0 = np.concatenate([REF[0], np.full(n, REF[1])])[None]; st = S.State(X0, np.zeros((1, n)), c, REF)
        res, t = [], 0
        for tc in sorted(tcs):
            S.advance(st, c, fs, REF, int(round(tc / 1e-3)) - t); t = int(round(tc / 1e-3)); res.append((st.X[0].copy(), st.z[0].copy()))
        return res
    kap = 0.7
    # without the E27 kappa results: 0.85 x the nominal simulated CCT of K (E22 run of wn_kn24, no washout), capped skipped
    nom = {r["bus"]: r for r in json.load(open(os.path.join(R27, "kn24_kaggle", "cct_wn_kn24_q0.02.json")))["rows"]}
    for b in range(1, 40):
        if ck:
            cc = [r for r in ck["rows"] if r["bus"] == b and r["ctrl"] == "wa_wo"][0]
            if cc["capped_d0"]: continue
            base = cc["sim_cct_s_d0"]
        else:
            if nom[b]["sim_capped"]: continue
            base = 0.85 * nom[b]["sim_cct_s"]
        fo = CT.build({"kind": "bus_fault", "bus": b})["fault_on"]
        for X, z in clear_states(S.Sys(fo["Pm"], fo["F"], fo["G"], kap), [max(base * f, 0.01) for f in (0.9, 1.0, 1.05, 1.1)]):
            out.append(dict(X=X, z=z, Pm=L.Pm, F=L.F, G=L.G, kappa=kap, delta=S.D_BASE, om0=S.OM_BASE, tag=f"kappa_bus{b}"))
    zt = np.load(os.path.join(ROOT, "results", "e18", "faulton_top10.npz"), allow_pickle=True)
    for ci in range(10):
        base = 1.3 * float(zt["cct_s"][ci])          # fallback: 1.3 x droop's simulated CCT (E18)
        if cn: base = [r for r in cn["rows"] if r["index"] == ci and r["ctrl"] == "wa_wo"][0]["sim_cct_s_d0"]
        fs = S.Sys(zt[f"fault_Pm_{ci}"], zt[f"fault_F_{ci}"], zt[f"fault_G_{ci}"])
        for X, z in clear_states(fs, [max(base * f, 0.01) for f in (0.9, 1.0, 1.05, 1.1)]):
            out.append(dict(X=X, z=z, Pm=zt[f"post_Pm_{ci}"], F=zt[f"post_F_{ci}"], G=zt[f"post_G_{ci}"], kappa=1.0,
                            delta=zt[f"post_delta_{ci}"].astype(float), om0=float(zt[f"post_om0_{ci}"]), tag=f"n1_{ci}"))
    import load_step as LS
    for b in (3, 4, 7, 8, 15, 16, 18, 20, 21, 23, 24, 25, 26, 27, 28, 29):
        for dP in (1000.0, 1500.0):
            p, eq = LS.post_step(b, dP)
            if eq is None or not eq["converged"]: continue
            out.append(dict(X=np.concatenate([REF[0], np.full(n, REF[1])]), z=np.zeros(n), Pm=p["Pm"], F=p["F"], G=p["G"], kappa=1.0,
                            delta=eq["delta"], om0=float(eq["om0"]), tag=f"load_b{b}_{dP:g}"))
    return out


def dropout_mask(rng):
    m = np.ones(k)
    if rng.random() < 0.5:
        for j in rng.choice(n, size=rng.integers(1, 4), replace=False):
            m[n - 1 + j] = 0.0
            if j > 0: m[j - 1] = 0.0
    return m


def train(gamma, sc):
    T = lambda a: torch.tensor(np.asarray(a, float), device=DEV)
    X = T([s["X"] for s in sc]); Z = T([s["z"] for s in sc]); Pm = T([s["Pm"] for s in sc]); F = T([s["F"] for s in sc]); G = T([s["G"] for s in sc])
    M = T([L.M * s["kappa"] for s in sc]); dl = T([s["delta"] for s in sc]); om = T([s["om0"] for s in sc])[:, None]
    coff, umax, Kt = T(L.coff), T(L.umax), T(K); dref, omref = T(REF[0]), float(REF[1]); I = torch.eye(n, device=DEV)
    rng = np.random.default_rng(0); net = Residual(gamma).to(DEV); opt = torch.optim.Adam(net.parameters(), lr=3e-3); log = []
    def em(Xs): return torch.cat([(Xs[:, 1:n] - Xs[:, :1]) - (dref[1:] - dref[0]), Xs[:, n:] - omref], 1)
    def f(Xs, Zs, mask):
        d, w = Xs[:, :n], Xs[:, n:]; dij = d[:, :, None] - d[:, None, :]
        Pe = (F * torch.sin(dij)).sum(-1) + (G * (torch.cos(dij) - I)).sum(-1)
        e = em(Xs) * mask; y = e @ Kt.T + net(e)
        u = torch.clamp(coff * w + y - Zs, -umax, umax)
        return torch.cat([2 * torch.pi * w, (Pm - u - Pe) / M], 1), (y - Zs) / TW
    for ep in range(EPOCHS):
        mask = T([dropout_mask(rng) for _ in sc]); Xs, Zs = X.clone(), Z.clone(); loss = 0.0; steps = int(ROLL / DT)
        for _ in range(steps):
            a1, b1 = f(Xs, Zs, mask); a2, b2 = f(Xs + DT / 2 * a1, Zs + DT / 2 * b1, mask); a3, b3 = f(Xs + DT / 2 * a2, Zs + DT / 2 * b2, mask)
            a4, b4 = f(Xs + DT * a3, Zs + DT * b3, mask)
            Xs = Xs + DT / 6 * (a1 + 2 * a2 + 2 * a3 + a4); Zs = Zs + DT / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
            ed = torch.cat([(Xs[:, 1:n] - Xs[:, :1]) - (dl[:, 1:] - dl[:, :1]), Xs[:, n:] - om], 1)
            loss = loss + (ed[:, :n - 1].pow(2).sum(1) + 4 * ed[:, n - 1:].pow(2).sum(1)).clamp(max=50.0).mean() / steps
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0 or ep == EPOCHS - 1:
            with torch.no_grad(): fin = ed.abs().max(1).values
            log.append(dict(ep=ep, loss=float(loss), n_close=int((fin < 1e-2).sum()), n=len(fin), lip_raw=float(net.lip()))); print(json.dumps(log[-1]), flush=True)
    return net, log


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(os.path.join(R27, "P"), exist_ok=True)
    if os.environ.get("E27_GAMMA"): gam = dict(given=dict(gamma=float(os.environ["E27_GAMMA"])))
    else: gam = compute_gamma()
    gamma = min(v["gamma"] for v in gam.values()); print("gamma", gamma, json.dumps({kk: v["gamma"] for kk, v in gam.items()}), flush=True)
    json.dump(dict(gammas=gam, gamma_train=gamma), open(os.path.join(R27, "res_gamma.json"), "w"), indent=1, default=float)
    if gamma <= 0: print("no proved gamma; stop"); sys.exit(0)
    sc = scenarios(); print("training states", len(sc), round(time.time() - t0, 1), "s", flush=True)
    net, log = train(gamma, sc)
    torch.save(net.state_dict(), os.path.join(R27, "res27.pt"))
    _, lip = numpy_phi(net)
    json.dump(dict(gamma=gamma, hidden=HID, epochs=EPOCHS, n_states=len(sc), tags=[s["tag"] for s in sc], lip_raw=lip, log=log,
                   seconds=round(time.time() - t0, 1)), open(os.path.join(R27, "res27_train.json"), "w"), indent=1)
    print("saved", round(time.time() - t0, 1))
