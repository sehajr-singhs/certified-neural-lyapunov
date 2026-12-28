"""E19b probe: why does a continuum window fail? Re-run one window's post-fault proof with a looser width abort and
print the enclosure width along the way. usage: python probe19b.py bus t_a d [w_fail]"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cct19, cover19
from drive import advance


def fault_at(B, t):
    """Fault-on enclosure at dyadic t: grid point k*HF, then the binary digits of the remainder."""
    k = int(t // cct19.HF); rem = t - k * cct19.HF
    st = B.fault_state(8 * k)
    e = 8
    while rem > 0:
        h = 2.0 ** -e
        if rem >= h:
            st, why = advance(B.lof, st, h, max_depth=22)
            if st is None: return None
            rem -= h
        e += 1
        if e > 40: raise ValueError("t not dyadic")
    return st


if __name__ == "__main__":
    bus = int(sys.argv[1]); ta = float(sys.argv[2]); d = float(sys.argv[3])
    if len(sys.argv) > 4: cct19.W_FAIL = float(sys.argv[4])
    B = cct19.Bus(bus); t0 = time.time()
    st = fault_at(B, ta)
    S, why = cover19.window_set(B, st, d)
    print("set width", cct19.wid(S), "r rad", np.sort(S[2].r)[-4:])
    r = B.post(S); r.pop("v", None)
    print(json.dumps(r), round(time.time() - t0, 1), "s")
