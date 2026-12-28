import sys, os, numpy as np
sys.argv = ["x"]; os.environ["E25_ALPHAS"] = "1"
sys.path.insert(0, "experiments/e16"); sys.path.insert(0, "experiments/e25")
src = open("experiments/e25/delay_smallsig.py").read().split("out = []")[0]
HERE = os.path.abspath("experiments/e25"); ROOT = os.path.abspath(".")
lines = [l for l in src.splitlines() if not l.startswith("HERE = ")]
exec("\n".join(lines))
for kf in ["kn24_q0.02", "kn32_q0.02"]:
    K = np.load(f"results/e25/{kf}_K.npy")
    for t in [0, 100, 150, 200, 250]:
        r = rho(K, t); print(kf, t, "rho/step", r, "decay time const s", -1e-3 / np.log(r) if r < 1 else float("inf"))
K = np.load("results/e22/wr_k60d07_a0.2_K.npy")
for t in [0, 150]: r = rho(K, t); print("a0.2", t, r, -1e-3 / np.log(r) if r < 1 else float("inf"))
