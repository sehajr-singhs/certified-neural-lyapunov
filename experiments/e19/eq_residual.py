"""E19: rigorous bound on the pre-fault vector field at the float equilibrium (d0, om0) used as the fault-on start and
as the centre of the e16 certificates: |M_i omega_i'| <= bound, i.e. the proofs hold for a model whose Pm differs from
the stored one by at most this much (the float point is an exact equilibrium of that model)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from ivm import IV
from integ import Model
from drive import ne39
L, CT = ne39()
md = Model(L.M, L.Pm, L.F, L.G, L.coff, L.umax)
x0 = np.concatenate([L.d0, np.full(L.n, L.om0)])
f = md.f_incl(IV(x0))
acc = f[L.n:]
res = dict(max_abs_Mi_wdot_upper=float((acc.sup_abs() * L.M).max()), max_abs_ddot_upper=float(f[:L.n].sup_abs().max()),
           om0=float(L.om0), note="delta' = 2 pi om0 is the common drift; e coordinates remove it")
print(res); json.dump(res, open(os.path.join(ROOT, "results", "e19", "equilibrium_residual.json"), "w"), indent=1)
