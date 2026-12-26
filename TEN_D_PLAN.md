# Getting a certificate to 10-D: diagnosis and plan (Dec 25, 2026)

Written as the plan I would run if I owned the project: what the rungs so far actually say, which assumption is
binding, and a ladder with kill tests. Every number traces to a results file named next to it.

## What the rungs say

| rung | result | source |
|---|---|---|
| 2-D | certified training certifies side 2.5 on all 5 seeds (CEGIS 1.8) | NOTES.md, E7 |
| 4-D, PD form | decrease genuinely fails on 5/5; the cause is rank: d^T(0.5 I + j j^T) d can fix one bad direction, and at 4-D there are two | E11, `results/e12_local_obstruction.json` |
| 4-D, learned metric | certifies on 5/5 with holes 0.05 to 0.10 (PARTIAL by the fixed rule) | E12 |
| 6-D, learned metric (full rung) | decrease genuinely fails on 5/5 under box-wide decrease; Hessian at x* positive, so the violations are off the equilibrium | NOTES.md, 6-D full rung |
| 8-D, cui1 probe | genuine violations of both conditions, local obstruction at x* deepens | NOTES.md, 8-D probe |

Every one of these asks for the decrease condition over the WHOLE centered box. A Lyapunov proof doesn't need that.

## The new diagnosis (E13, `experiments/e13/rho_probe.py`, `results/e13/`)

The region-of-attraction (sublevel-set) form only needs, for some level rho:
(i) {V < rho} (the component containing x*) stays inside the box, i.e. rho <= c_out = min of V on the box boundary, and
(ii) decrease holds wherever V < rho.

For each final 6-D learned-metric network, E13 estimated c_out (dense face grids + PGD on every face) and v_viol, the
lowest V among float64-confirmed decrease violations (dense 11^6 grid + PGD pushing toward low-V violations). This
is a search, not a certificate: the true certifiable rho can only be lower.

| seed | c_out | v_viol (lowest-V violation) | v_viol / c_out | where the lowest-V violation sits (fraction of half-width) |
|---|---|---|---|---|
| 0 | 0.00410 | 0.02474 | 6.0 | 0.92 |
| 1 | 0.00166 | 0.00241 | 1.5 | 0.93 |
| 2 | 0.00159 | 0.00725 | 4.5 | 0.65 |
| 3 | 0.00232 | 0.00461 | 2.0 | 0.52 |
| 4 | 0.00328 | 0.00371 | 1.1 | 0.50 |

A radius scan near x* (20,000 points at each of 0.001 to 0.1 of the half-width, seed 0) found no violation, which
agrees with E12's positive Hessian at x*.

**On all five seeds, the lowest violation sits above c_out.** The 6-D violations that closed the rung are all
outside the largest sublevel set the box allows. The binding constraint is the box, not the decrease condition: V
is low along some direction all the way to a face, so its level sets leak out of the box long before they reach a
violation. The catch: these networks were never trained for this, so the sublevel set that fits is tiny, 0.01 to
0.19% of the box (`box_share_inside_rho_hat`). The diagnosis says the fix is the formulation and the shape of V, not
more verifier time and not necessarily a richer class.

The unrestricted net with its tangent plane removed (cui1, final chain checkpoints; the first pass used round-1
checkpoints by mistake and is discarded) is the opposite case, on all five seeds: about 10,000 confirmed violations
each, the lowest-V one at 1 to 7% of the half-width from x*, with V there between 0 and 0.00002. No sublevel set
can help a net that fails at the equilibrium, which matches E12's negative Prop-2 Hessian at x* for this class
(`results/e13/rho_probe_6d_cui1_final.json`). So the two classes fail for different reasons: the metric class fails
on shape (fixable by the ROA objective), cui1 fails locally (fixable only by step 2 below, or not at all).

## Step 2 done first: a sound certificate at every rung up to 10-D (E13b, Dec 25)

`experiments/e13/quad_cert.py`: V = e^T P e from the shifted Lyapunov equation (A + beta/2 I)^T P + P (A + beta/2 I) = -I
on the active block, with the sin/cos Taylor remainder bounded in closed form (|r_i| <= (1/2M_i) sum_j (|F_ij|+|G_ij|)
(e_di - e_dj)^2). It proves Prop 2 at beta = 1 on the whole sublevel set {V <= rho}, with no verifier and no hole, at
any dimension. `results/e13/quad_cert.json`:

| slice | dim | certified rho | extent (fraction of half-width) | inside box | droop unsaturated |
|---|---|---|---|---|---|
| 5 | 2 | 5.23e-3 | 0.57 to 0.66 | yes | yes |
| 5, 9 | 4 | 1.98e-3 | 0.35 to 0.41 | yes | yes |
| 4, 5, 9 | 6 | 4.52e-4 | 0.15 to 0.19 | yes | yes |
| 4, 5, 8, 9 | 8 | 2.55e-4 | 0.11 to 0.15 | yes | yes |
| 3, 4, 5, 8, 9 | 10 | 1.78e-4 | 0.09 to 0.12 | yes | yes |
| 2 / 6 / 7 as the fifth bus | 10 | 1.42e-4 to 1.52e-4 | 0.08 to 0.13 | yes | yes |
| 10 as the fifth bus | 10 | 4.41e-6 | 0.004 to 0.02 | yes | yes |
| 1 as the fifth bus | 10 | 3.10e-6 | 0.009 to 0.05 | yes | **no**: droop saturates, not valid |
| all ten | 20 | none | the full state has the rotational zero mode; needs reduced coordinates | | |

`experiments/e13/quad_check.py` checks each one independently with the repo's own `SwingDynamics` and `LinearDroop`
(saturation included): 200,000 random states inside each set plus 50,000 on its boundary, no violation, minimum Prop-2
margin +1.2e-6 to +9.6e-5 (`results/e13/quad_check.json`).

What this is and isn't: a real, sound 10-D certificate of the same decrease condition the neural rungs use, but small
(at 10-D the set reaches about a tenth of the half-width). The neural work is now about growing it: train
V = e^T P e + (learned correction) in the ROA form, starting from a V that is already certified on this ellipsoid, and
verify the larger sublevel set. The quadratic set is the floor every neural result has to beat at each dimension. Searching the Lyapunov weight Q
(`quad_opt.py`, 4,000 diagonal draws per slice) gave no larger set than Q = I on any slice, so the limit is the
remainder bound, not the choice of Q; growth has to come from the learned correction (`results/e13/quad_opt.json`).

## First neural growth past the quadratic floor (E14, 6-D, an estimate, not yet a certificate)

`experiments/e14/roa_train.py` trains V = e^T L L^T e + |phi(e) - phi(0)|^2, initialised exactly at the certified
quadratic, in the ROA form (decrease only where V < 1, V >= 1 kept on the box boundary, a growing target box).
The first version could not grow at all, because the learned term only added to V; making the quadratic part
learnable fixed that. On the 6-D slice (buses 4, 5, 9), 6,000 steps (`results/e14/roa_4_5_9.json`):

| V | largest box inside the region (fraction of half-width) | how it is known |
|---|---|---|
| certified quadratic | 0.043 | proved (closed form) |
| ROA-trained neural V | 0.10 | sampling (20,000 points per box) + 16,384 PGD starts finding no Prop-2 violation inside {V < 1} |

That is 2.3 times wider per axis, about 160 times the volume in 6-D, with no violation found, but it is a search
result. The next step is the sound check of "V(x) >= 1 OR F(x) >= 0" over the box with the verifier (alpha,beta-CROWN
on a Kaggle GPU), then the same at 10-D, where the run is in progress (`results/e14/roa_3_4_5_8_9_result.json`; the 10-D
quadratic floor is a box of 0.020 of the half-width).

## The full system, all ten generators moving (E13d/e, Dec 25)

What "10-D" meant so far: one Lyapunov function (not per-machine certificates) on a slice where 5 generators move
and the other 5 are pinned at x*. The grid has 10 generators and 20 states. `experiments/e13/quad_cert_full.py`
certifies the FULL system in the 19 coordinates that remain after removing only the uniform angle shift (9 relative
angles, all 10 frequencies; the common-frequency mode stays, because the droop damps it). A tighter remainder bound
(each generator's remainder is a quadratic form, maximized exactly over the level set by an eigenvalue) gains 7.9x in
level over the crude bound; the level is then capped where generator 1's droop would saturate (its headroom is only
0.0144 Hz), so saturation, not the proof, is what binds. Result (`results/e13/quad_cert_full.json`, "final"):
rho = 2.02e-6, relative angles up to about 0.0028 to 0.0037 rad, frequencies up to 0.0013 to 0.0144 Hz.
`quad_check_full.py`: 400,000 full 20-D states (with random uniform angle shifts, saturating droop), no violation,
minimum margin +3.4e-6. This is a real certificate of the whole ten-machine grid, but a small one: it is the floor.

## 10-D neural run: failed (E14)

The ROA-trained network on the 10-D slice (buses 3, 4, 5, 8, 9) ended with a genuine Prop-2 violation inside its
claimed region (PGD min F = -0.085, `results/e14/roa_3_4_5_8_9_result.json`). So at 10-D the only certified result is the
quadratic one. The 6-D neural growth (0.10 vs 0.043) is still a search estimate until the verifier checks it.

## The plan

**1. Train in the ROA form (the main change).** Replace box-wide decrease with the sublevel-set objective:
- decrease hinge only where V < rho: penalize relu(-F(x)) * 1[V(x) < rho], verified as the disjunction
  "V(x) >= rho OR F(x) >= 0" over the box, which CROWN handles by bounding both sides on each subregion;
- a boundary term that keeps V >= rho on the box faces (that is the c_out constraint above);
- grow rho (or the sublevel volume) during training once both conditions hold.
This is the formulation used in recent certified neural Lyapunov control work (Yang, Dai, Shi, Hsieh, Tedrake and
Zhang, ICML 2024; Shi et al. CT-BaB), and the existing certified-training machinery (training-time BaB, the PGD
hinge, the batched CROWN bounds) already has every piece.

**2. Prove the neighbourhood of x* exactly instead of punching a hole.** Linearize at x*, solve the Lyapunov
equation for the quadratic part, and prove a small ellipsoid with an explicit bound on the Taylor remainder. That
costs nothing in dimension and removes the hole device, which is where 4-D seed 0 needed 0.10 instead of 0.05.

**3. Give V the physics.** Write V = (energy function of the lossless swing model) + learned metric correction.
The energy part scales with the number of generators by construction and already decreases except for the
transfer-conductance (loss) terms, so the network only has to learn the lossy correction. That keeps the function
class right as dimension grows, which is exactly where the PD form failed at 4-D.

**4. Verify differently above 6-D.** Input-space BaB tiles grow as 3^d (8 at 2-D, 728 at 6-D, 59,048 at 10-D), so
it can't be the verifier at 10-D. Use alpha,beta-CROWN with activation splitting on a GPU (Kaggle), warm-started from
the training cells (training-aware verification), on the disjunctive ROA condition.

**5. Climb with kill tests, counterexample search first at every rung.**

| rung | gate to pass before the next rung | if it fails |
|---|---|---|
| 6-D ROA retrain (buses 4, 5, 9), 5 seeds | sound certificate of {V < rho} on 5/5 with box share well above the 0.01 to 0.19% the current nets allow; CE search clean inside {V < rho} | the formulation alone is not enough: add step 3 before moving up |
| 8-D (buses 4, 5, 8, 9) | same, plus the energy-structured V | stop and report the 8-D wall with its cause |
| 10-D (five generators) | same | report the largest certified rung honestly |

Every rung keeps the three-way honesty vocabulary (genuine violation / float32 artifact / no counterexample found)
and the three-verifier cross-check.

## What to bring to Prof. Cui

The E13 table above, and one question before spending compute: is the ROA (sublevel-set) form acceptable for the
paper's claim, given that her eq. (4) region is already a sublevel-set statement? If yes, step 1 at 6-D is the next
experiment.

## E16 (Dec 26): saturation inside the certificate, full ten-machine NE39, proved in interval arithmetic

`experiments/e16/lure_q.py`, `adapt.py`, `check.py`, `cct.py`, `cct_tailored.py`, `popov.py`; results in `results/e16/`.

Method: every coupling term phi_ij(r_i - r_j) and every saturating droop u_i(w_i) is a sector nonlinearity on a box
(rigorous sector bounds: 40,001-point grid plus a Lipschitz margin for couplings, exact endpoints for the droop).
Loop transformation plus congruence makes the S-procedure LMI linear in (Q = P^-1, T); containment of {V <= 1} in
every box is linear in Q; maximize log det Q. After the solve, the stored P and multipliers are checked in
interval arithmetic (mpmath.iv Cholesky of the negated LMI, of P, and of every m^2 P - c c^T). Then the boxes are
adapted (inactive boxes tightened to their extent, active ones widened, step accepted only if the proved set grows),
for pair angle boxes and per-generator frequency boxes.

| certificate | beta | log det P^-1 | rel. angle extent (rad) | freq extent (Hz) | coverage of true ROA, median over 500 dirs | real-dynamics check, 400k states |
|---|---|---|---|---|---|---|
| E13 Taylor quadratic | 1 | n/a | 0.0028 to 0.0037 | 0.0013 to 0.0144 | 0.0011 | pass |
| E16 uniform boxes (0.5, w 0.1) | 1 | -43.4 | 0.14 to 0.37 | 0.06 to 0.64 | 0.037 | pass (max -1.38) |
| E16 adaptive pair + freq boxes | 1 | -28.6 | 0.29 to 0.55 | 0.10 to 0.78 (gen 1: 0.33, 23x its 0.0144 Hz saturation point) | 0.102 | pass (max -1.59) |
| E16 adaptive pair + freq boxes | 0.1 | -12.8 | 0.58 to 0.97 | 0.21 to 1.00 | 0.173 | pass (max -1.96) |

Critical clearing times (bolted fault at generator k's internal bus, E_k = 0, temporary; certified = first exit of
the fault-on trajectory from the proved set, 1 ms grid; simulated = bisection, 20 s horizon):

| fault gen | simulated CCT (s) | E13 | E16 beta=1 adaptive | E16 beta=0.1 adaptive |
|---|---|---|---|---|
| 1 | >1.5 (stable to horizon) | 0.001 | 0.391 | >=1.5 (never leaves the set) |
| 2 | 0.495 | 0 | 0.135 | 0.214 |
| 3 | 0.581 | 0 | 0.144 | 0.231 |
| 4 | 0.645 | 0 | 0.136 | 0.227 |
| 5 | 0.625 | 0 | 0.146 | 0.241 |
| 6 | 0.616 | 0 | 0.131 | 0.208 |
| 7 | 0.743 | 0 | 0.155 | 0.246 |
| 8 | 0.594 | 0 | 0.137 | 0.195 |
| 9 | 0.467 | 0 | 0.111 | 0.177 |
| 10 | >1.5 (stable to horizon) | 0 | 0.160 | 0.335 |
Median certified/simulated: 0.23 (beta 1), 0.37 (beta 0.1). Every fault is proved stable for clearing within 111 ms
(beta 1) / 177 ms (beta 0.1); typical breaker clearing is 50 to 100 ms.

Fault-tailored certificates (one LMI per fault with trajectory points as constraints, Kaggle, uniform boxes) gave
only small gains over the uniform-box general certificate (59 to 140 ms); superseded by the adaptive boxes.
Lur'e-Postnikov (energy-like) certificate: first solve failed the interval check at pivot 114/119 (margin too
small); rerunning on Kaggle with a larger margin and exact-V evaluation.
