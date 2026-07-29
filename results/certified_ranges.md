# Certified region: where it sits, per variable

Every number below is the per-axis bound of the certified box itself, so the
ranges are EXACT, not sampled inner estimates. The certified region of this
pipeline is an axis-aligned box, not a V-sublevel set: rho is a box side length.
The certified property is (4b), Lie = grad V . f(x, u_droop(x)) < 0, over the
whole box, verified by CROWN plus input-space branch-and-bound and audited by
an independent PGD attack.

## 2-D slice, generators 5

Certified rho = 2.5 on all of seeds 0, 1, 2, 3, 4. Prop-2 rate beta = 3.9688 on the rho = 1.0 sub-box. Box offset off the equilibrium: inner = 0.05.

| variable | unit | equilibrium | certified min | certified max | width |
|---|---|---|---|---|---|
| delta_5 | rad | 0.4089 | 0.4589 | 2.9589 | 2.5000 |
| delta_5 | deg | 23.43 | 26.29 | 169.53 | 143.24 |
| omega_5 | Hz | -0.0000 | 0.0500 | 2.5500 | 2.5000 |

All other 18 of the 20 state coordinates are pinned exactly at x*, zero width. Nothing is certified for states in which they move.

## 4-D slice, generators 5, 9

Certified rho = 2.5 on all of seeds 0, 1, 2, 3, 4. Prop-2 rate beta = 3.9688 on the rho = 1.0 sub-box. Box offset off the equilibrium: inner = 0.05.

| variable | unit | equilibrium | certified min | certified max | width |
|---|---|---|---|---|---|
| delta_5 | rad | 0.4089 | 0.4589 | 2.9589 | 2.5000 |
| delta_5 | deg | 23.43 | 26.29 | 169.53 | 143.24 |
| omega_5 | Hz | -0.0000 | 0.0500 | 2.5500 | 2.5000 |
| delta_9 | rad | 0.4289 | 0.4789 | 2.9789 | 2.5000 |
| delta_9 | deg | 24.57 | 27.44 | 170.68 | 143.24 |
| omega_9 | Hz | 0.0000 | 0.0500 | 2.5500 | 2.5000 |

All other 16 of the 20 state coordinates are pinned exactly at x*, zero width. Nothing is certified for states in which they move.

## The same ranges next to where the grid actually runs

Reference bands, all read from this repo or derived from the shipped grid model:

| reference | delta scale (rad) | omega scale (Hz) | source |
|---|---|---|---|
| operating point (equilibrium) | delta_5* = 0.4089 | omega* = 0 | results/equilibrium_seed0.npy |
| droop saturation, gen 5 | n/a | 0.4528 | max_action_5 / linear_coff_5 |
| droop saturation, gen 9 | n/a | 0.5648 | max_action_9 / linear_coff_9 |
| simulated disturbance envelope | 0.3 | 0.4 | experiments/e6_algorithm2.py::disturbances |
| her 'smaller region' training std | 0.2 | 0.5 | experiments/e0_reproduce.py DELTA_STD_SMALL/OMEGA_STD_SMALL |

Reading it plainly. The certified region is large but it is not where the grid
runs. It is offset off the equilibrium by 0.05 in every varying coordinate and
extends 2.5 further out, so it covers frequency deviations from 0.05 Hz to
2.55 Hz and angles from about 26 deg to 170 deg at generator 5, while normal
operation sits at omega = 0 and delta_5 = 23.4 deg. The equilibrium is outside
the certified region, not merely near its edge, and so is the whole
small-signal neighbourhood the grid normally occupies. Nearly the entire
certified frequency range is past droop saturation (0.453 Hz at generator 5), so what is certified is
large-excursion behaviour under a hard-saturated controller.

## What happens at the operating point itself

The gap above is not only a gap in what was verified. Evaluating the trained V
directly on a grid over the operating envelope, x* +/- 0.3 rad and +/- 0.4 Hz,
gives the following. This is dense evaluation, NOT verification: it certifies
nothing, but a positive Lie it finds is a genuine violation at a real state.

| slice | points | fraction with Lie >= 0, violating (4b) | max Lie | fraction violating Prop 2 at beta | min Prop-2 F |
|---|---|---|---|---|---|
| 2-D | 1681 | 49.9% | 35.975 | 46.8% | -30.288 |
| 4-D | 28561 | 46.2% | 56.285 | 45.9% | -50.486 |

So (4b) does not merely go unverified near the operating point, it genuinely
fails there for this V, on about half the envelope, with Lie as large as
+36.0. Moving the
certified box onto x* would not succeed with the network as trained. The box is
offset because the property is false nearby, not because the verifier was weak.

Part of that is structural and unavoidable. V is a function of the reduced
coordinates z = [delta_i - delta_1, omega_i - omega_1], in which the Lie
derivative is exactly 0 at the equilibrium, so strict (4b) negativity cannot hold
on any region containing x*. That argument alone would suggest Proposition 2 is
the fix, since Lie <= -beta (V - V*) admits equality at x* with both sides 0.
The measurement says otherwise: at the certified beta the Prop-2 condition is
also violated on 47% of the same envelope, min F = -30.3.
So the failure near x* is not only the structural zero, the trained V is simply
not a valid Lyapunov function on the operating neighbourhood. That is consistent
with what E2 already found on the as-trained net, that V is not positive definite
at x* (34% of directions in a 0.02 ball have V < V*, NOTES.md).

The reason is visible in the protocol rather than mysterious: certified training
optimizes the CROWN bound over the offset box and nowhere else, so V's behaviour
on the operating neighbourhood is unconstrained by the loss and unmeasured by the
headline rho. Shifting the certified region onto the operating conditions is
therefore a retraining question, not a re-verification question: the target box
has to include the operating neighbourhood, under Prop 2 rather than strict (4b)
so the equilibrium is admissible, and (4a) positive definiteness has to be
enforced at x* at the same time. None of that has been run, and nothing here
claims it would succeed.
