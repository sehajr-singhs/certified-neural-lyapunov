"""E26 diagnostic: one delay-LMI attempt. usage: python diag.py <K stem in results/e22> <hM_s> <c,c,...> <feas|logdet> [codesign]"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
import lk_delay as D
stem, h, cs, obj = sys.argv[1], float(sys.argv[2]), [float(v) for v in sys.argv[3].split(",")], sys.argv[4]
K = np.load(os.path.join(ROOT, "results", "e22", stem + "_K.npy")); Pr = np.load(os.path.join(ROOT, "results", "e22", stem + "_P.npy"))
Mt = D.mats(K); sv = D.s_split(np.linalg.inv(Pr), D.sat_rows(Mt))
sol, log = D.attempt(K, h, cs, sv, Mt, objective=obj)
os.makedirs(os.path.join(ROOT, "results", "e26"), exist_ok=True)
json.dump(log, open(os.path.join(ROOT, "results", "e26", f"diag_{stem}_h{h:g}_{obj}.json"), "w"), indent=1, default=float)
