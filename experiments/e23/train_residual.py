"""E23b: train a neural residual on top of the certified wide-area controller, inside the certificate.

u = sat(c w + K e + phi(e)),  phi(e) = gamma * (N(e) - N(0)) / Lip(N),  N an MLP with 1-Lipschitz activations (tanh),
so ||phi(e)|| <= gamma ||e|| for every e, the condition proved in residual_gamma.py. Lip(N) is the product of the layers'
spectral norms, computed exactly by SVD at every step, so the bound holds for the trained network, not only on samples.
Training data (her style of objective, aimed at clearing time): for each of the 39 bus faults, the post-fault state at
clearing times slightly beyond the wide-area controller's simulated CCT (states it loses) and inside it; loss = mean
over a 3 s post-fault rollout of angle and frequency error, plus a divergence penalty.
Env: E23_TAG (E22 stem), E23_GAMMA, E23_EPOCHS, E23_HID.
"""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "e16")); sys.path.insert(0, os.path.join(ROOT, "experiments", "e18"))
import lure_q as L, contingency as CT
torch.set_default_dtype(torch.float64)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_default_device(DEV)
TAG = os.environ.get("E23_TAG", "wa_k20_d0.5_w4"); GAMMA = float(os.environ.get("E23_GAMMA", "0.5"))
EPOCHS = int(os.environ.get("E23_EPOCHS", "300")); HID = int(os.environ.get("E23_HID", "64"))
R = os.path.join(ROOT, "results", "e22"); n, k = L.n, L.k
K = torch.tensor(np.load(os.path.join(R, TAG + "_K.npy")))
cct = {r["bus"]: r for r in json.load(open(os.path.join(R, f"cct_{TAG}.json")))["rows"]}
T = lambda a: torch.tensor(np.asarray(a, float))
M, Pm, F, G, coff, umax, d0, om0 = T(L.M), T(L.Pm), T(L.F), T(L.G), T(L.coff), T(L.umax), T(L.d0), float(L.om0)
DT = 2e-3


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(k, HID), nn.Linear(HID, HID), nn.Linear(HID, n)
        nn.init.normal_(self.l3.weight, std=1e-2); nn.init.zeros_(self.l3.bias)   # nonzero, else Lip = 0 and no gradient
    def lip(self):
        return torch.linalg.matrix_norm(self.l1.weight, 2) * torch.linalg.matrix_norm(self.l2.weight, 2) * torch.linalg.matrix_norm(self.l3.weight, 2)
    def raw(self, e):
        return self.l3(torch.tanh(self.l2(torch.tanh(self.l1(e)))))
    def forward(self, e):
        z = self.raw(e) - self.raw(torch.zeros(1, k))
        lp = self.lip()
        return GAMMA * z / torch.clamp(lp, min=1e-12) if float(lp) > 0 else z * 0.0


def err(X):
    return torch.cat([(X[:, 1:n] - X[:, :1]) - (d0[1:] - d0[0]), X[:, n:] - om0], 1)


def f(X, phi, Pmv, Fm, Gm):
    d, w = X[:, :n], X[:, n:]; dij = d[:, :, None] - d[:, None, :]
    Pe = (Fm * torch.sin(dij)).sum(-1) + (Gm * (torch.cos(dij) - torch.eye(n))).sum(-1)
    e = err(X); v = coff * w + e @ K.T + (phi(e) if phi is not None else 0.0)
    u = torch.clamp(v, -umax, umax)
    return torch.cat([2 * torch.pi * w, (Pmv - u - Pe) / M], 1)


def rk4(X, phi, *a):
    k1 = f(X, phi, *a); k2 = f(X + DT / 2 * k1, phi, *a); k3 = f(X + DT / 2 * k2, phi, *a); k4 = f(X + DT * k3, phi, *a)
    return X + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def clearing_states():
    """Fault-on trajectories under the wide-area controller (no residual), states at 0.9, 1.0, 1.05, 1.1 x sim CCT."""
    X0 = []
    for b in range(1, 40):
        r = cct[b]
        if r["sim_capped"]: continue
        fo = CT.build({"kind": "bus_fault", "bus": b})["fault_on"]; fa = (T(fo["Pm"]), T(fo["F"]), T(fo["G"]))
        X = torch.cat([d0, torch.full((n,), om0)])[None]; t = 0.0; targets = [0.9, 1.0, 1.05, 1.1]; ti = 0
        with torch.no_grad():
            while ti < len(targets):
                if t >= targets[ti] * r["sim_cct_s"] - 1e-9: X0.append(X[0].clone()); ti += 1; continue
                X = rk4(X, None, *fa); t += DT
    return torch.stack(X0)


if __name__ == "__main__":
    t0 = time.time(); X0 = clearing_states(); print("training states", X0.shape, round(time.time() - t0, 1), "s", flush=True)
    net = Residual(); opt = torch.optim.Adam(net.parameters(), lr=3e-3); pre = (Pm, F, G)
    log = []
    for ep in range(EPOCHS):
        X = X0.clone(); loss = 0.0; steps = int(3.0 / DT)
        for s_ in range(steps):
            X = rk4(X, net, *pre)
            e = err(X); loss = loss + (e[:, :n - 1].pow(2).sum(1) + 4 * e[:, n - 1:].pow(2).sum(1)).clamp(max=50.0).mean() / steps
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0 or ep == EPOCHS - 1:
            with torch.no_grad(): fin = err(X).abs().max(1).values
            log.append(dict(ep=ep, loss=float(loss), n_recovered=int((fin < 1e-2).sum()), n=len(fin), lip_raw=float(net.lip())))
            print(json.dumps(log[-1]), flush=True)
    # exact bound check of the trained network: product of spectral norms (float64 SVD) and the scaled output gain
    with torch.no_grad():
        s = [float(torch.linalg.svdvals(l.weight)[0]) for l in (net.l1, net.l2, net.l3)]
    torch.save(net.state_dict(), os.path.join(R, f"{TAG}_residual_g{GAMMA:g}.pt"))
    json.dump(dict(tag=TAG, gamma=GAMMA, hidden=HID, epochs=EPOCHS, layer_spectral_norms=s, lip_bound=GAMMA, log=log,
                   note="phi(e) = gamma (N(e) - N(0)) / prod(spectral norms), so ||phi(e)|| <= gamma ||e|| exactly"),
              open(os.path.join(R, f"{TAG}_residual_g{GAMMA:g}.json"), "w"), indent=1)
    print("saved", round(time.time() - t0, 1), "s")
