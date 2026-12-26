"""Retrain the Algorithm 2 controller with the corrected (monotone) band-recover matrix, same recipe as e6."""
import os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import e6_algorithm2 as E6
from data import load_system
from dynamics import SwingDynamics
from lyapunov import LyapunovOnState
from controller import LinearDroop
seed = 0; s = load_system(); n = s["n"]; dyn = SwingDynamics(s)
xstar = torch.tensor(np.load(os.path.join(ROOT, "results", f"equilibrium_seed{seed}.npy")), dtype=torch.float32).reshape(1, -1)
V = LyapunovOnState(s); V.load_state_dict(torch.load(os.path.join(ROOT, "results", f"lyap_cegis_seed{seed}.pt"))); V.eval()
cond = E6.LyapunovCondition(s, V, LinearDroop(s), mode="4b", x_star=xstar)
ctrl = E6.train_rnn(s, dyn, xstar, cond, use_lyap=True, seed=seed)
torch.save(ctrl.state_dict(), os.path.join(ROOT, "results", f"rnn_lyap_fixed_seed{seed}.pt"))
w = torch.linspace(-0.5, 0.5, 2001); x = torch.zeros(2001, 2 * n); 
mono = []
for i in range(n):
    x2 = x.clone(); x2[:, n + i] = w; u = ctrl(x2)[:, i].detach()
    mono.append(bool((u[1:] - u[:-1] >= -1e-7).all()))
print("monotone per generator:", mono)
