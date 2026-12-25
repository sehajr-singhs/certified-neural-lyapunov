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
