"""E19b (continuum in t_c, second pass): push the cover19 coverage [0, t_cov] of every bus toward its pointwise CCT.

What cover19 did (unchanged here): a clearing-time window [t_a, t_a + d] is turned into one thin parallelotope that
encloses every post-clearing state {phi_fault(s; y): s in [0, d], y in X(t_a)} (cover19.window_set), and that set is
integrated under the post-fault field until its rigorous e^T P e bound drops below 1 for one of the proved sets S_P.

Why cover19 stopped (probe19b.py): late in the post-fault transient a droop limiter sits on its kink for a long time.
cct19.Bus.post then freezes that input at mid(sat(c [W])) and adds the whole input range as an Alekseev term each step,
which removes that machine's damping from the Jacobian and grows the enclosure exponentially (0.006 -> 0.05 in 0.1 s
on the bus 2 window at t_a = 0.84399 s, whose neighbor had just entered S). cover19 could only answer by halving the
window and redoing the whole post-fault integration, down to d = 2^-14 s, and its sessions ran out of time.

Changes in this pass (all of them keep the statement rigorous; each set is still an enclosure of the true flow):
  1. split-on-growth: when a post-fault enclosure gets wider than W_SPLIT, its parallelotope xh + B [r] is cut in two
     along the generator r_j with the largest |B_j| rad(r_j), and each half is integrated on from the SAME time. The
     union of the halves is the parent set, so the proof holds when every piece enters S. No work before the split is
     redone. At most MAX_PIECES pieces per window.
  2. kink-aware nominal field (Lohner2): for a limiter that straddles its kink on the a priori box, the nominal input is
     either the frozen constant (as before) or the LINEAR droop plus a constant offset, whichever leaves the smaller
     Alekseev range. The deviation sat(c w) - c w is monotone in w, so its range on [W] is exact:
         [min(0, umax - c w_hi), max(0, -umax - c w_lo)];
     the linear choice keeps the droop damping inside the Jacobian.
  3. adaptive windows: after a proved window the next one is twice as long (up to D_MAX); a failed one is halved,
     down to D_MIN. cover19 restarted every window at 2^-7 s.
  4. resume: a bus can start at a dyadic t_start already covered by cover19 (its windows are in results/e19/cover/ or
     in the run logs, see cover_partial.json); the fault-on enclosure at t_start is rebuilt by exact dyadic steps.
     The covered statement is then [0, t_start] (cover19) union [t_start, t_cov] (this run).
Output: results/e19/cover19b/bus_XX.json (checkpointed after every window).
usage: python cover19b.py <buses comma list> [fresh]   env E19B_BUDGET (s per bus), E19_PROCS
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ivm import IV, matmul, up, U
from integ import Lohner, Model, qinv, hull0h
from drive import advance
import cct19, cover19

OUTDIR = os.path.join(ROOT, "results", "e19", "cover19b")
W_SPLIT = float(os.environ.get("E19B_WSPLIT", "0.01"))
W_FAIL = 0.05                      # a single piece wider than this (after splitting is exhausted) fails the window
H_MAX = 2.0 ** -int(os.environ.get("E19B_HMAX", "7"))   # largest post-fault step (cct19: 2^-7)
GROW_AFTER = int(os.environ.get("E19B_GROWAFTER", "3"))  # double the window after this many proved in a row
SPLIT_L = float(os.environ.get("E19B_SPLITL", "0"))   # > 0: split on the longest generator |B_j| rad r_j instead
SPLIT_GROW = float(os.environ.get("E19B_GROW", "0"))
MAX_PIECES = int(os.environ.get("E19B_PIECES", "8"))
D_START = 2.0 ** -7; D_MAX = 2.0 ** -6; D_MIN = 2.0 ** -20
KINK_NOMINAL = os.environ.get("E19B_KINK", "1") == "1"
BUDGET = float(os.environ.get("E19B_BUDGET", "1e9"))
DEADLINE = float(os.environ.get("E19B_DEADLINE", "1e18"))   # wall-clock epoch seconds: stop every bus by then


class Lohner2(Lohner):
    """integ.Lohner with the kink-aware nominal input for straddling limiters (point 2 of the module doc)."""

    def step(self, st, h):
        md = self.md; p = self.p; N = self.N; n = md.n
        xh, B, r = st
        X0 = self.box(st)
        Y = self.apriori(X0, h)
        if Y is None: return None, None, "picard"
        cls, umid, urad = md.classify(Y)
        strad = cls == 2
        lin_nom = np.zeros(n, bool); off = np.zeros(n); orad = np.zeros(n)
        if KINK_NOMINAL and strad.any():
            cw = Y[n:] * md.c
            lo, hi = cw.lo(), cw.hi()
            dlo = np.minimum(0.0, md.umax - hi); dhi = np.maximum(0.0, -md.umax - lo)   # range of sat(cw) - cw
            # the float subtraction umax - hi may round: widen the range by one rounding unit on each side
            dlo = dlo - U * 2 * np.abs(dlo) - 2.0 ** -1000; dhi = dhi + U * 2 * np.abs(dhi) + 2.0 ** -1000
            om = 0.5 * dlo + 0.5 * dhi
            orr = up(np.maximum(dhi - om, om - dlo) + U * np.abs(om))
            lin_nom = strad & (orr < urad)
            off = np.where(lin_nom, om, 0.0); orad = np.where(lin_nom, orr, 0.0)
            if lin_nom.any():
                # the Alekseev bound needs the NOMINAL path from [x0] inside [Y] as well. On [Y] the nominal field is
                # f_true + (g - off) / M with |g - off| <= orad, so check [x0] + [0, h] (f_incl([Y]) + that) in [Y];
                # if it fails, fall back to the frozen constant (which lies inside f_incl and needs no check).
                fy = md.f_incl(Y)
                ex = np.zeros(N); ex[n:] = up(orad / md.M * (1 + 4 * U))
                fy = IV(fy.m, up(fy.r + ex))
                if not np.all((X0 + hull0h(fy, h)).subset_of(Y)):
                    lin_nom[:] = False; off[:] = 0.0; orad[:] = 0.0
        cls_t = cls.copy(); cls_t[lin_nom] = 0
        mdl = md
        if lin_nom.any():
            # nominal u_i = c_i w_i + off_i for these generators: fold the constant into Pm (Pm - off), rounding below
            mdl = Model.__new__(Model); mdl.__dict__.update(md.__dict__)
            mdl.Pm = md.Pm - off
            prr = U * np.abs(mdl.Pm) * 2                       # rounding of Pm - off, added to the deviation radius
            orad = np.where(lin_nom, up(orad + prr), 0.0)
        Xb = IV(np.stack([Y.m, X0.m, xh]), np.stack([Y.r, X0.r, np.zeros(N)]))
        tm, tr = mdl.taylor(Xb, cls_t, umid, p)
        J = IV(tm[1, 0, :, 1:], tr[1, 0, :, 1:])
        V = self.vbound(J, h)
        if V is None: return None, None, "picardV"
        hp = [IV(np.float64(1.0))]
        for k in range(1, p + 1): hp.append(hp[-1] * h)
        Phi = IV(tm[0, 2, :, 0], tr[0, 2, :, 0])
        Dphi = IV(np.eye(N))
        for k in range(1, p):
            Phi = Phi + IV(tm[k, 2, :, 0], tr[k, 2, :, 0]) * hp[k]
            Dphi = Dphi + IV(tm[k, 1, :, 1:], tr[k, 1, :, 1:]) * hp[k]
        Phi = Phi + IV(tm[p, 0, :, 0], tr[p, 0, :, 0]) * hp[p]
        Dphi = Dphi + matmul(IV(tm[p, 0, :, 1:], tr[p, 0, :, 1:]), V) * hp[p]
        Delta = IV(np.zeros(N))
        if strad.any():
            rad_in = np.where(lin_nom, orad, urad)
            db = IV(np.zeros(N)); db.r[n:][strad] = up(rad_in[strad] / md.M[strad])
            Delta = matmul(V, db) * h
            Delta = IV(Delta.m * 0.0, up(np.abs(Delta.m) + Delta.r))
            if Delta.r.max() > self.strad_tol: return None, None, "straddle"
        Mb = matmul(Dphi, B)
        A = Mb.m
        key = np.linalg.norm(A, axis=0) * (r.r + 1e-300)
        perm = np.argsort(-key)
        Q, _ = np.linalg.qr(A[:, perm])
        Qinv = qinv(Q)
        cen = Phi + Delta + matmul(Mb, IV(r.m))
        xh_new = cen.m.copy()
        s = cen - xh_new
        r_new = matmul(Qinv, s) + matmul(matmul(Qinv, Mb), IV(np.zeros(N), r.r))
        info = dict(strad=int(strad.sum()), lin_nom=int(lin_nom.sum()),
                    rem=float((np.abs(tm[p, 0, :, 0]) + tr[p, 0, :, 0]).max() * h ** p))
        return (xh_new, Q, r_new), Y, info


def split(st):
    """Two parallelotopes whose union contains xh + B [r]: cut [r_j] in half for the j of largest |B_j| rad r_j."""
    xh, B, r = st
    j = int(np.argmax(np.linalg.norm(B, axis=0) * r.r))
    out = []
    for sg in (-1.0, 1.0):
        m = r.m.copy(); rr = r.r.copy()
        half = r.r[j] * 0.5
        m[j] = r.m[j] + sg * half
        rr[j] = up(half + 2 * U * (np.abs(m[j]) + np.abs(r.m[j]) + half))
        out.append((xh.copy(), B.copy(), IV(m, rr)))
    return out


def post_split(B, st):
    """cct19.Bus.post with split-on-growth (and Lohner2 when KINK_NOMINAL). All pieces must enter S."""
    wid = cct19.wid
    lo = Lohner2(B.mp, p=cct19.P_ORDER)
    stack = [(0.0, st, 2.0 ** -8, 0, W_SPLIT)]
    pieces = 1; t_enter = 0.0; maxw = wid(st); nsteps = 0; certs = set()
    while stack:
        t, s, h, good, thr = stack.pop()
        v = B.vs(s)
        if min(v) < 1:
            t_enter = max(t_enter, t); certs.add(int(np.argmin(v))); continue
        done = False
        while not done:
            if t >= cct19.T_POST:
                return dict(proved=False, reason="timeout", t=t, steps=nsteps, pieces=pieces, max_width=maxw)
            w = wid(s)
            lo.strad_tol = max(1e-8, 5e-2 * w)
            new, Y, info = lo.step(s, h)
            rtol_ = max(1e-10, 1e-2 * w)
            if new is None or info["rem"] > rtol_:
                h *= 0.5; good = 0
                if h < 2.0 ** -24:
                    return dict(proved=False, reason=f"step underflow ({info if new is None else 'rem'})", t=t,
                                steps=nsteps, pieces=pieces, max_width=maxw)
                continue
            s = new; t += h; nsteps += 1; good += 1
            w = wid(s); maxw = max(maxw, w)
            if B.certs[0].vpoint(s[0]) > 1e4:
                return dict(proved=False, reason="diverged", t=t, steps=nsteps, pieces=pieces, max_width=maxw)
            v = B.vs(s)
            if min(v) < 1:
                t_enter = max(t_enter, t); certs.add(int(np.argmin(v))); done = True; break
            glen = float((np.linalg.norm(s[1], axis=0) * s[2].r).max()) if SPLIT_L > 0 else 0.0
            if (SPLIT_L > 0 and glen > SPLIT_L) or (SPLIT_L <= 0 and w > thr) or w > W_FAIL:
                if pieces < MAX_PIECES:
                    # a child is split again only after it has grown by SPLIT_GROW over its own starting width
                    a, b = split(s); pieces += 1
                    stack.append((t, b, h, 0, max(W_SPLIT, SPLIT_GROW * wid(b)))); s = a; good = 0
                    thr = max(W_SPLIT, SPLIT_GROW * wid(a))
                    continue
                if w > W_FAIL:
                    return dict(proved=False, reason=f"width > {W_FAIL} with {pieces} pieces", t=t, steps=nsteps,
                                pieces=pieces, max_width=maxw)
            if good >= 3 and info["strad"] == 0 and info["rem"] < 1e-2 * rtol_ and h < H_MAX:
                h *= 2; good = 0
    return dict(proved=True, t_enter=t_enter, certs=sorted(certs), steps=nsteps, pieces=pieces, max_width=maxw)


def fault_at(B, t):
    """Fault-on enclosure at a dyadic time t: grid point k * HF (cct19 cache), then the binary digits of the rest."""
    k = int(t // cct19.HF); rem = t - k * cct19.HF
    st = B.fault_state(8 * k)
    if st is None: return None
    e = 8
    while rem > 0:
        hh = 2.0 ** -e
        if rem >= hh:
            st, why = advance(B.lof, st, hh, max_depth=22)
            if st is None: return None
            rem -= hh
        e += 1
        if e > 45: raise ValueError(f"t = {t!r} is not dyadic")
    return st


PRIOR_FN = os.path.join(ROOT, "results", "e19", "cover19b_prior.json")


def build_prior():
    """results/e19/cover19b_prior.json: per bus the pointwise target t_target = proved_cct_s (results/e19/bus), and
    the stretch [0, prior_covered_s] already covered by cover19 (its finished JSON in results/e19/cover/, else the
    contiguous proved windows in its run logs, the same rule as from_log.py), with the last proved window length."""
    import from_log
    logs = [os.path.join(ROOT, "results", "e19", f) for f in json.load(open(os.path.join(ROOT, "results", "e19", "cover_partial.json")))["logs"]]
    win = {}
    for fn in logs:
        for b, line in from_log.lines(fn):
            try: dct = json.loads(line)
            except Exception: continue
            if "t_a" in dct: win.setdefault(b, []).append(dct)
    rows = {}
    for b in range(1, 40):
        tgt = json.load(open(os.path.join(cct19.BUSDIR, f"bus_{b:02d}.json")))["proved_cct_s"]
        fn = os.path.join(ROOT, "results", "e19", "cover", f"bus_{b:02d}.json")
        if os.path.exists(fn):
            o = json.load(open(fn)); W = o["windows"]; t_in = o["t_in_fault_boxes_in_S"]; src = f"results/e19/cover/bus_{b:02d}.json"
        elif b in win:
            W = win[b]; t_in = min(w["t_a"] for w in W); src = "cover19 run logs (" + ", ".join(os.path.basename(f) for f in logs) + ")"
        else:
            rows[b] = dict(t_target=tgt, prior_covered_s=None, prior_source=None, t_in_s=None, d_last=None); continue
        end = t_in; dl = None
        for a, d in sorted((w["t_a"], w["d"]) for w in W if w["proved"]):
            if a == end: end = a + d; dl = d
        rows[b] = dict(t_target=tgt, prior_covered_s=end, prior_source=src, t_in_s=t_in, d_last=dl)
    json.dump(rows, open(PRIOR_FN, "w"), indent=1)
    return rows


def prior(bus):
    return json.load(open(PRIOR_FN))[str(bus)]


def t_in_phase(B, t_target):
    """cover19 step (1): [0, t_in] where every fault-on a priori box is already inside S."""
    t_in = 0.0; st = B.grid[0]
    while t_in < t_target:
        log = []
        new, why = advance(B.lof, st, cct19.HF, max_depth=22, log=log)
        if new is None: break
        if any(min(B.vs((Y.m.copy(), np.eye(len(Y.m)), IV(np.zeros(len(Y.m)), Y.r)))) >= 1 for (_, Y, _) in log): break
        st = new; t_in += cct19.HF
    return t_in, st


def cover_bus(bus, t_target, fresh=False, budget=BUDGET):
    os.makedirs(OUTDIR, exist_ok=True)
    fn = os.path.join(OUTDIR, f"bus_{bus:02d}.json")
    t0 = time.time(); B = cct19.Bus(bus)
    old = json.load(open(fn)) if os.path.exists(fn) else None
    out = dict(bus=bus, t_target=t_target,
               settings=dict(P_ORDER=cct19.P_ORDER, T_POST=cct19.T_POST, W_SPLIT=W_SPLIT, W_FAIL=W_FAIL,
                             MAX_PIECES=MAX_PIECES, SPLIT_GROW=SPLIT_GROW, SPLIT_L=SPLIT_L, H_MAX=H_MAX, GROW_AFTER=GROW_AFTER, D_START=D_START, D_MAX=D_MAX, D_MIN=D_MIN,
                             KINK_NOMINAL=KINK_NOMINAL, budget_s=round(budget), HF=cct19.HF))
    if old is not None and old.get("finished"): return old
    pr = prior(bus); pc = None if fresh else pr["prior_covered_s"]
    d = D_START
    prior_seconds = float(old.get("seconds", 0.0)) if old is not None else 0.0
    windows = list(old.get("windows", [])) if old is not None and not fresh else []
    if old is not None and not fresh and old.get("covered_to_s", 0.0) > (pc or 0.0):
        pc = float(old["covered_to_s"])
        last = [w["d"] for w in windows if w.get("proved")]
        if last:
            d = 2.0 ** np.floor(np.log2(last[-1]))
    if pc is not None and pc >= t_target:
        out.update(finished=True, stop="already covered by cover19", prior_covered_s=pc, prior_source=pr["prior_source"],
                   t_in_s=pr["t_in_s"], covered_to_s=pc, n_windows=0, n_proved=0, windows=[], seconds=0.0)
        json.dump(out, open(fn, "w"), indent=1); return out
    if pc is not None and pc > 0:
        t_start = pc; out.update(prior_covered_s=pc, prior_source=pr["prior_source"], t_in_s=pr["t_in_s"])
        if pr["d_last"]: d = 2.0 ** np.floor(np.log2(pr["d_last"]))
        st = fault_at(B, t_start)
        if st is None:
            out.update(finished=True, covered_to_s=pc, stop="fault-on enclosure failed at t_start"); json.dump(out, open(fn, "w"), indent=1); return out
    else:
        t_start, st = t_in_phase(B, t_target); out.update(prior_covered_s=None, prior_source=None, t_in_s=t_start)
    ta = t_start; covered = t_start; streak = 0; stop = "reached t_target"
    while ta < t_target - 1e-15:
        if time.time() - t0 > budget or time.time() > DEADLINE: stop = "time budget"; break
        dd = min(d, t_target - ta)
        tw = time.time()
        S, why = cover19.window_set(B, st, dd)
        r = post_split(B, S) if S is not None else dict(proved=False, reason=why)
        rec = dict(t_a=ta, d=dd, proved=r["proved"], reason=r.get("reason"), t_enter=r.get("t_enter"),
                   pieces=r.get("pieces"), steps=r.get("steps"), max_width=r.get("max_width"),
                   sec=round(time.time() - tw, 1))
        windows.append(rec); print(bus, json.dumps(rec), flush=True)
        if r["proved"]:
            nst, why = advance(B.lof, st, dd, max_depth=22)
            covered = ta + dd
            if nst is None: stop = f"fault-on enclosure failed at {covered}"; break
            st = nst; ta = covered; streak += 1
            d = min(2 * dd, D_MAX) if streak >= GROW_AFTER else dd
            if streak >= GROW_AFTER: streak = 0
        else:
            d = dd / 2; streak = 0
            if d < D_MIN: stop = f"window below D_MIN at t_a = {ta}: {r.get('reason')}"; break
        if len(windows) % 10 == 0:
            out.update(finished=False, covered_to_s=covered, n_windows=len(windows), windows=windows,
                       seconds=round(prior_seconds + time.time() - t0, 1)); json.dump(out, open(fn, "w"), indent=1)
    out.update(finished=(stop != "time budget"), stop=stop, covered_to_s=covered, n_windows=len(windows),
               n_proved=sum(w["proved"] for w in windows), windows=windows, seconds=round(prior_seconds + time.time() - t0, 1))
    json.dump(out, open(fn, "w"), indent=1)
    return out


def run_job(i, n, procs, bus, t_target, fresh):
    """Job i of n on procs workers: a fair share of the time left before DEADLINE (and at most BUDGET)."""
    import math
    share = (DEADLINE - time.time()) / max(1, math.ceil((n - i) / procs)) if DEADLINE < 1e17 else BUDGET
    return cover_bus(bus, t_target, fresh, budget=min(BUDGET, max(300.0, share)))


if __name__ == "__main__":
    if sys.argv[1] == "prior":
        for b, r in build_prior().items(): print(b, r)
        sys.exit()
    buses = [int(b) for b in sys.argv[1].split(",")]
    fresh = len(sys.argv) > 2 and sys.argv[2] == "fresh"
    P = json.load(open(PRIOR_FN))
    procs = int(os.environ.get("E19_PROCS", "1"))
    jobs = [(i, len(buses), procs, b, P[str(b)]["t_target"], fresh) for i, b in enumerate(buses)]
    if procs > 1:
        from multiprocessing import Pool
        with Pool(procs) as pool: pool.starmap(run_job, jobs, chunksize=1)
    else:
        for j in jobs: run_job(*j)
