# NOTES, running log of discrepancies, pins, and dead ends

Kept for the meeting. Everything here is something the code or the tooling forced,
not something the plan predicted. Dead ends are logged as carefully as successes.

## Environment (verified 2026-07-13)

- Host: Windows 11, CPU only, no CUDA GPU. All verification timings in this repo
  are CPU wall-clock and will be reported as such, because the spec says Colab and
  the reader may run CPU-only.
- Python: Anaconda 3.13.9. The bare `python` alias on this machine is the broken
  Windows Store shim, so the interpreter is invoked by full path
  `C:/Users/sehaj/anaconda3/python.exe`. The Makefile uses `python` and expects a
  real interpreter on PATH.
- torch: 2.13.0+cpu installed from the pytorch.org cpu index. numpy 2.3.5,
  scipy 1.16.3, matplotlib 3.10.6 were already present.
- OpenMP clash: importing torch alongside Anaconda's MKL raises
  `OMP: Error #15: libiomp5md.dll already initialized`. Every entry point sets
  `KMP_DUPLICATE_LIB_OK=TRUE` before importing torch. This is the documented
  Anaconda+torch workaround on Windows, it does not affect numerics here because
  we never run heavy multithreaded BLAS inside the verifier loop.

## Verifier tooling

- PyPI `auto_LiRPA` is pinned at 0.3 (only 0.2 and 0.3 exist on the index). The
  `JacobianOP` operator and GenBaB non-ReLU (sin, cos) branching we depend on are
  NOT on PyPI, so `auto_LiRPA` must be installed from GitHub `main`. Installing the
  PyPI wheel would silently give a verifier that cannot bound the Lie derivative.
  Recorded so nobody "fixes" requirements.txt back to pip.
- GitHub `main` `auto_LiRPA` (installs as version 0.7.2) pins `python ~=3.11.0`,
  but this host is 3.13.9. Installed with `--ignore-requires-python`; the package
  runs correctly on 3.13 (imports, JacobianOP, and CROWN bounds all work). The pin
  is conservative, not a real 3.13 incompatibility.
- Installing `auto_LiRPA` 0.7.2 downgraded torch from 2.13.0 to 2.11.0+cpu (its
  dependency pin). The dynamics port tests were re-run on 2.11.0 and still pass.
- IBM CROWN repo (IBM/CROWN-Robustness-Certification): confirmed dead on a modern
  stack exactly as the spec predicted. It imports
  `from tensorflow.contrib.keras.api.keras.models import Sequential`, and
  `tensorflow.contrib` was removed in TF 2.0, so it needs TF 1.x. It is also wired
  for image classifiers (`setup_mnist`, `setup_cifar`, MNIST/CIFAR data loaders),
  not control systems. Error class: `ModuleNotFoundError` at import against a
  TF1-only `tensorflow.contrib` API. We did not force a TF1 environment, we moved
  to the maintained PyTorch auto_LiRPA as planned.

## ELU is not natively supported, and the fix

- This `auto_LiRPA` build registers `BoundSin` and `BoundCos` (trig works) plus
  `BoundTanh`, `BoundSigmoid`, `BoundGelu`, `BoundSoftplus`, `BoundAtan`,
  `BoundExp`, but there is NO `BoundElu`. Feeding a torch `ELU` gives
  `NotImplementedError: unsupported operation onnx::Elu`. Her Lyapunov net uses
  ELU, so this had to be resolved before any certification.
- Fix, keeping her exact ELU function: express it in natively-boundable ops,
  `ELU(x) = relu(x) - relu(1 - exp(-relu(-x)))`. The exp argument is confined to
  [x_min, 0] so it cannot overflow, and every op (relu, exp, sub) has a bound
  class. Verified: this identity matches `torch.nn.ELU` to 6e-8, and CROWN /
  CROWN-Optimized produce SOUND bounds on it (checked against dense sampling),
  with CROWN-Optimized recovering the exact interval on the test case. sin+cos
  bounding is likewise sound and tight (CROWN-Optimized upper bound 1.647 vs true
  1.644). Capability gate script: scratchpad/cap_test.py, promoted to
  tests/test_verifier_ops.py.
- Consequence for the port: `src/lyapunov.py` uses this ELU identity so the same
  V is both trained in PyTorch and bounded by CROWN without re-expressing anything
  at verification time. tanh is available as a fallback activation if the relu/exp
  ELU ever proves too loose under BaB, noted but not currently needed.

## Discrepancies between her paper and her code (paper is ground truth for notation)

1. Angle dynamics scaling. Paper eq (1a) writes `delta_dot_i = omega_i`. Her code
   integrates `delta_dot_i = 2*pi*omega_i` (her `omega_scale = 2*pi`), because her
   omega is a per-unit frequency in Hz and the angle is in rad, so the 2*pi is the
   Hz-to-rad/s conversion. We keep her convention so E0 reproduces her numbers, and
   the paper will state the 2*pi explicitly.

2. Damping term. Paper eq (1b) has `- D_i omega_i` in the swing equation. Her
   continuous training dynamics (`state_transfer1_continuous` bottom-right block is
   zero) drop the explicit damping and let the controller u supply all damping. We
   match her code for the certified closed loop and load D only for reference. The
   paper's limitations section will note the certificate is for the un-damped-plus-
   controller model she actually trains against.

3. Controller inside the certified loop. V_phi is trained with the saturated LINEAR
   droop law (`Lyapunov_Train_ref` uses `self.linear_coff`), not the stacked-ReLU
   RNN controller (that is Algorithm 2, a separate learned controller regularised by
   the same V). So the Lie-derivative certificate is for the closed loop
   `f(x, u_droop(x))`. The droop law is piecewise linear, which CROWN handles
   exactly. Logged because it would be wrong to certify V against the RNN loop it
   was not trained on.

4. Reduced coordinates. V is a function of the reference-subtracted 18-D state
   `z = [delta_i - delta_1, omega_i - omega_1]` (her `minus_ref_one`), not the raw
   20-D state. Working in relative angles removes the swing model's rotational
   symmetry so the equilibrium is isolated. The verification graph reduces the raw
   box to z before V, and the Lie derivative uses the reduced dynamics `xdot @ R`.

## Data provenance (unmodified, under upstream/)

- `IEEE_39bus_Kron.mat`, `Sol_lossy_std_0221.mat` from
  Wenqi-Cui/Lyapunov-Regularized-RL. Kron reduction to 10 generator buses via the
  pg-sync-models MATLAB toolbox, NE39 data from Chow's power system toolbox
  (paper ref [25]), droop coefficients from MATLAB `fmincon`. We only read them.
- Decoded constants: n=10, omega_R=376.991 rad/s (2*pi*60), M_i = H_i/30,
  D_i = 5/6 (unused in training dynamics), Pm = A field, F = K cos(gamma),
  G = -K sin(gamma). The lossy conductance coupling is the G cos(.) term.

## Port validation (tests/test_dynamics.py, all pass)

- torch SwingDynamics vs an independent numpy transcription of her transfer-matrix
  dynamics: max abs diff 6.4e-7 over 64 random states, at the float32 constant
  precision of the module buffers (spec bar is 1e-6).
- hand-computed two-bus lossy system: max abs diff 1.6e-8.
- saturated droop clips to +/- max_action and is exactly coff*omega in the band.
  Note: driving omega to ~100 breaks the clip identity in float32 by catastrophic
  cancellation (coff*omega ~ 1e4), so tests saturate at omega=1, which is already
  past saturation since coff_i > max_action_i for every bus.

## Verification method actually used (and the deviation from the brief)

The brief names JacobianOP + GenBaB + alpha-beta-CROWN. We use auto_LiRPA's CROWN
bounds on a computation graph in which the gradient of the one-hidden-layer ELU
net is written analytically in boundable ops (linear, relu, exp, elementwise mul),
times the sin/cos dynamics, plus an input-space branch-and-bound in
src/verify.py. This is sound (every op has a bound class, and every certificate is
re-checked by an independent multi-start PGD attack in audit_verified; a
certificate is rejected if the attack finds any violation), and for a shallow net
the analytic gradient graph is exact and tighter than JacobianOP graph expansion.
The Jacobian route stays the right tool for deeper nets. This deviation is stated
plainly in the paper's Verification Formulation section, it is not hidden.

## (4a) is genuinely violated on the as-trained net, not just (4b)

E2 finding worth flagging: the as-trained V is not positive definite at the
equilibrium. In a 0.02 ball around x*, 34% of directions have V < V*, and CROWN
finds a genuine (4a) counterexample on the gen-5 annulus (V - V* = -0.008). E0
reported V > V* on 100% of its training samples, so this is the same sampling gap
as (4b), showing up in the condition that was supposed to be trivial. The CEGIS
net certifies (4a) there with margin +0.097.

## Two-bus reduced-coordinate equilibrium trap (dead end, then fix)

First two-bus gate failed (certified rho = 0). Cause: V(x) = net(R x) sees only
the bus differences z = [delta_2 - delta_1, omega_2 - omega_1], so offsetting all
four raw coordinates by [INNER, INNER+rho] sweeps through z = 0 (equal offsets),
which is the equilibrium, where the Lie derivative is structurally 0 and no region
can certify it < 0. The margin loss relu(lie + 0.3) then fought an impossible
target near z = 0 and collapsed V. Fix: pin bus 1 (the reference) at x* and vary
only bus 2, exactly as the gen-5 slice pins every bus but gen 5. After the fix the
bus-2 annulus has dense max Lie -0.41 and certifies.

## Full 20-D (rung 3) failure is genuine, not a verifier timeout

The slice-hardened CEGIS net genuinely violates (4b) in the full 20-D state even
at radius 0.01 (a real counterexample, Lie = +4.52), because CEGIS was scoped to
the gen-5 slice and off-slice behavior is unconstrained, so retraining on the
slice can worsen it elsewhere. Reported as a genuine violation, not incompleteness.
Full-state CEGIS / certified training is the clear next step.

## Verifier cross-check (Task 1): analytic vs JacobianOP, they AGREE

Built a second, independent certification path (src/graphs_jacobian.py) that forms
the Lie derivative through auto_LiRPA's JacobianOP, which expands the gradient nodes
itself and shares nothing with the analytic gradient of src/graphs.py. auto_LiRPA
expands the JacobianOP node through the relu/exp ELU graph fine. Cross-check on seed
0 (results/verifier_crosscheck_seed0.json):
  - Soundness scan, 24 boxes: both paths bound the same F, so a sound lb from one
    must never exceed a sound ub from the other. Contradictions = 0, worst gap 0.0.
    This is the check a PGD audit cannot do, because an unsound verifier certifies
    false properties and PGD failing to find a CE is what that looks like inside.
  - Prop-2 beta: analytic 3.9375, JacobianOP 3.9375 (identical).
  - E5 far region: both return "violation".
  - Certified rho (4b): analytic 2.0 vs JacobianOP 1.25. The analytic path is
    tighter (lb -32.5 vs -125.0 on the fixed box), so it certifies a larger region.
    Looser JacobianOP certifying a smaller region is expected, not a disagreement,
    and the soundness scan rules out the analytic path certifying anything false.
Conclusion: the hand-rolled analytic path is validated as sound AND tighter, so it
stays as the specialized implementation with JacobianOP as the standard cross-check.
JacobianOP eager forward returns zeros (symbolic placeholder), so counterexample
search always uses the analytic function via certify_box(eval_cond=...).

## dReal (Task 2) does not build on Windows

pip has only an sdist for dreal (dreal-4.20.4.1.tar.gz), no Windows wheel, and the
source build needs Bazel + IBEX which do not build on Windows, same class of dead
end as the IBM CROWN repo. The dReal baseline encoding is provided runnable on
Colab/Linux (Colab is Linux, `pip install dreal` works there).

Update (2026-07-15): numbers produced on WSL2 Ubuntu 24.04, not Colab. The pip
`dreal` wheel exists only up to cp311, so the run used a uv-provisioned Python
3.11 venv; the wheel ships only the bindings, so libibex (from ppa:dreal/dreal,
the 24.04 build) and the CoinOR/nlopt shared libs were extracted from their debs
without sudo and put on LD_LIBRARY_PATH. dReal 4.21.06.2, delta=1e-3. Result
(results/dreal_seed0_rung{1,2}.json, dreal_seed0_control.json): rung 1 two-bus
gate delta-unsat in 0.14s, rung 2 gen-5 slice delta-unsat in 0.45s, both agreeing
with CROWN, and a positive control on the as-trained far region returns delta-sat
in 0.37s, agreeing with CROWN's genuine violation there. Both certified regions
are low-dimensional so dReal is sub-second; it does NOT exceed budget, so the
earlier "rung 2 expected to time out" guess was wrong and is not written anywhere.

## Algorithm 2 (Task 3): controller reproduced, fault numbers not, certificate extends

Reproduced her decentralized monotone stacked-ReLU controller and trained it on a
differentiable rollout with her Lyapunov regularizer relu(Lie + beta(V-V*)). Honest
outcome (results/e6_seed0.json):
  - Cost on a fixed eval set: droop 0.695, RNN-no-Lyap 0.715, RNN-Lyap 0.943. Near
    the equilibrium linear droop is close to LQR-optimal, so the learned controller
    matches it (no-Lyap) or trades cost for stability (Lyap). Her 19% reduction NOT
    reproduced. Suspected reason: 19% comes from the large-excursion post-fault fault
    (lines 1-39 and 2-3 tripped at t=6s), and the shipped data is pre-fault Kron only,
    so we cannot re-derive the post-fault reduced network and modeled the disturbance
    as an initial perturbation, where droop is already near-optimal.
  - Transient: both controllers hold at moderate kicks and both lose sync at a large
    kick (2.5), so the selective gen-9 desync is NOT reproduced, same missing-data
    reason. Reported straight.
  - Re-certification (the point): CEGIS V certifies (4b) to rho=2.0 with the learned
    RNN controller in the closed loop, same as droop. The certificate extends to her
    learned controller, not only the droop law used to train V. This is the result
    that answers her question for the learned policy.
Fixed a real bug first: the three controllers were being compared on different
disturbance batches (shared advancing generator); now a fixed eval set.

## Finalization (2026-07-15): certified rho and the bound ladder

Two numbers were inconsistent across documents and are now resolved, each against
the JSON that produces it.

Certified rho for the gen-5 (4b) CEGIS result is 2.0, not 1.5. The 1.5 was a grid
artifact: E3 and E4 scanned rho only up to 1.5, so they reported the grid cap. E5's
finer sweep (results/e5_seed0.json) and the JacobianOP cross-check
(results/verifier_crosscheck_seed0.json) both find the true boundary is 2.0 with a
genuine counterexample at 2.5. Extended E4 and E3 (and E2 for 4a) grids to 2.5 to
match E5. Verified the CEGIS network is byte-identical after the E4 re-run (md5
unchanged), because the retrain frontier is capped at 1.5 independently of the eval
grid, so no downstream re-run was needed. Across five seeds the (4b) rho is
2.0/2.0/1.5/1.5/2.0 = 1.8 +/- 0.24, so 2.0 is the seed-0 value and the modal value,
reported as such, not as uniform. (4a) certifies to 2.5.

Bound ladder: the old site table showed IBP/CROWN/CROWN-Opt = -129.5/-132.2/-54.8,
CROWN looser than IBP, which looks impossible. Investigated: it is NOT a code bug.
On the wide +/-0.5 box centred at the equilibrium with the as-trained network, plain
backward CROWN is genuinely looser than interval propagation because the Lie graph
multiplies grad V by xdot and relaxing a product over a wide range can beat CROWN's
linear relaxation, while CROWN-Optimized recovers. On 3 of 4 boxes tested the ladder
is monotone. We now report it on the certified CEGIS annulus, where it is monotone
and tells a cleaner story: IBP -132.0 (useless), CROWN -32.5, CROWN-Optimized +2.0,
the only bound that clears zero and certifies. e3 now writes bound_ladder_cegis_annulus.

## Certified training direction (2026-07-20): reading Shi et al. and the feasibility probe

New direction from Prof. Cui: replace post-hoc CEGIS with certified training, differentiating
through the CROWN bound so V is verifiable from the start (arXiv:2411.18235, Shi, Li, Hsieh,
Zhang, "Certified Training with Branch-and-Bound for Lyapunov-stable Neural Control", method
name CT-BaB). Read the PDF (extracted to scratchpad), the load-bearing mechanics are:

1. Differentiable certified bound in the loss. They optimize arg min_theta sigma(g_bar(B)),
   where g_bar(B) is the CROWN UPPER bound on a violation model g, computed by auto_LiRPA via
   linear bound propagation, which is differentiable in the weights because every relaxation and
   propagation step is differentiable. g encodes the whole Lyapunov spec as one scalar:
   g(x) = min( rho - V(x), sigma(decrease) + sum_i sigma(box-exit) ), and g <= 0 is the property.
   The min encodes the implication V(x)<rho -> (decrease AND stays in B). This is Eq. (3)-(5).
2. Overall loss Eq. (5): mean over subregions of [ sigma(g_bar + eps) + lambda sigma(g_PGD + eps) ]
   + L_extra. First term is the certified-bound hinge (the point), second is a PGD hinge that
   clears easy counterexamples fast, L_extra controls the region size.
3. Region size in the objective (Eq. 7, L_extra). They FIX rho=1 and grow the fraction of B whose
   samples satisfy V(x)<rho, penalizing V(x)>rho-eps when that fraction is below rho_ratio. This
   is how "size of certified region" enters the objective without differentiating an implicit
   boundary, and they note it is load-bearing: drop it and the spec is met trivially by collapsing
   the ROA to nothing.
4. Training-time BaB (Sec 2.3). They keep a dynamic dataset D of non-overlapping subregions
   covering B, initialized as a grid with max side length l, and each epoch split only the HARD
   subregions (those with g_bar>0) into two along the dimension that minimizes the resulting loss
   (Eq. 6). This is what keeps BaB tractable in the loop, splitting effort concentrates on the hard
   pieces instead of a uniform fine grid.
5. Training-aware verification. Export the final D as "pre-split" regions to warm-start test-time
   alpha,beta-CROWN. Verification (soundness) still comes from the full BaB verifier, not the
   training bound.
Their headline on 2-D quadrotor output feedback: 11x faster verification and 164x larger verified
ROA vs a CEGIS baseline.

What maps and what deviates for our system:
- Their decrease is discrete-time V(x_{t+1})-V(x_t) <= -kappa V(x_t). Ours is continuous-time
  Lie(x) = grad V . f < 0 and Prop-2 Lie <= -beta(V-V*). Same shape, and graphs.py already
  computes F = -(Lie + beta(V-V*)) as its prop2 forward, so the differentiable spec is already
  built, it just needs to be bounded with grad flowing instead of under no_grad.
- They CO-TRAIN u and V. We train V ONLY against the FIXED saturated linear droop law Cui trains
  against, matching the existing CEGIS setup. Logged as a deliberate deviation: our question is
  whether V can be made verifiable-by-construction, not controller co-design. Stated in the report.
- Certified region metric. To compare apples-to-apples with the CEGIS number (rho=2.0 is a BOX
  SIDE of the gen-5 annulus, not a V-sublevel), we measure achieved certified rho with the SAME
  certify_box bisection CEGIS used, and keep the three-verifier cross-check. Certified training
  only changes how V is produced, not how rho is measured or audited.

Feasibility probe (2026-07-20, the one real risk, now cleared). Built the gen-5 slice box
[0.05,0.55]^2 on dims (4,14), ran auto_LiRPA compute_bounds(method='CROWN') on the analytic
LyapunovCondition mode 4b with V params requires_grad and NO no_grad, then backward through
relu(-lb+0.1). Result: CROWN lb = -0.657 (as-trained net fails there, expected), lb.requires_grad
True, and the gradient reaches net.dense1.weight with norm 7.09 and all 500 entries nonzero. So the
CROWN certified margin over a region IS differentiable to V's weights in THIS exact stack (torch
2.11.0+cpu, auto_LiRPA 0.7.2, py 3.13.9) on CPU. The whole certified-training method is executable
here without a GPU. This is the gate for Task 2 and it passed before any training code was written.

## Warm-start guarantee for the controlled comparison (2026-07-21, per Prof. Cui)

Prof. Cui wants the 2-D slice rerun on the SAME network we already have, not a fresh one, so E7
(certified training) vs E4 (CEGIS) is a controlled comparison with the training METHOD as the only
variable. Both start from the identical as-trained lyap_seed{k}.pt weights, same architecture, same
equilibria; E4 repairs that net against finite counterexamples, E7 refines it by differentiating
through the CROWN bound. If E7 quietly initialized a new random net the comparison would be
meaningless, so this is now enforced in code, not left to convention:

- src/certified_train.py grew `_warmstart_V(system, warmstart, require_warmstart)`. With
  require_warmstart=True (the default, and what e7 always passes) a missing or None checkpoint
  RAISES FileNotFoundError instead of silently building a fresh net, which is what the old
  `if warmstart is not None and os.path.exists(...)` guard did. The load is strict=True, so the
  checkpoint must be the same architecture or load_state_dict itself raises.
- It returns a warm-start fingerprint (abspath, warmstart_loaded=True, init_param_l2 = L2 norm of
  all params right after the load) that train() passes through and e7 copies into
  results/e7_seed{k}.json. So each result proves on its face that V was warm-started from the exact
  checkpoint and refined, never reinitialized. require_warmstart=False stays only as an escape hatch
  for future from-scratch scaling experiments and is never used by the 2-D comparison.

Verified on the seed-0 smoke: warmstart_loaded True, the loaded weights are the lyap_seed0.pt net
(not the LyapunovOnState random init), and training descends from that point.

## E7 driver (2026-07-21): closes the SCALING.md forward-reference

experiments/e7_certified_train.py now exists (SCALING.md referenced it before it was written). Per
seed k it: warm-starts training from lyap_seed{k}.pt, saves lyap_certtrain_seed{k}.pt, then measures
the headline certified rho with the IDENTICAL audited certify_box path E4 used (reused verbatim via
`from e4_cegis import max_certifiable_rho, slice_box, INNER, GI`, CROWN, eps=0, min_width=0.03,
time_budget=30, PGD audit reject < -1e-3, rho grid 0.5..2.5), and Prop-2 beta with the same audited
bisection E3 rung2 used (rho=1.0 annulus, min_width=0.04). The headline comes ONLY from certify_box;
the training-time BaB frac/min_lb is written as a diagnostic and labelled as such. It then runs the
JacobianOP cross-check (analytic vs auto_LiRPA gradient path, plus the lb<=ub soundness scan, reused
from verifier_crosscheck) and the dReal (4b) SMT encoding (reused from dreal_baseline, records
dreal_unavailable on this Windows host, runs on Colab/Linux) on the certified-trained V. Writes
results/e7_seed{k}.json with slice_dim as a field. It refuses slice_dim>2, so the 2-D gate is
enforced in code and nothing above 2-D can run from it.

## E7 results (2026-07-21): certified training beats CEGIS on the same network, same verifier

HEADLINE FINDING (Prof. Cui's framing, recorded verbatim for the record): on the gen-5 2-D slice,
certified training certifies E7 rho = 2.5 on ALL FIVE seeds, against CEGIS rho = 2.0 (seed 0; 1.8 +/-
0.24 over five seeds), on the SAME warm-started network, at the SAME Prop-2 rate beta = 3.97, read out
of the SAME audited certify_box bisection. A larger certified region than CEGIS on the identical
network at the same beta, verifiable-by-construction rather than repaired. This is what clears the 2-D
gate and earns the later dimensional climb.

Ran experiments/e7_certified_train.py --all, five seeds, on the anaconda python (3.13.9, torch
2.11.0+cpu, auto_LiRPA 0.7.2), KMP_DUPLICATE_LIB_OK=TRUE. Numbers, all from the identical audited
certify_box E4/E3 used, not the training-time BaB:

  seed  E7 rho  E7 beta   CEGIS rho  CEGIS beta   jac agree  soundness contra  warmstart
  0     2.5     3.9688    2.0        3.9688       True       0                 True (L2 19.09)
  1     2.5     3.9688    2.0        3.9688       True       0                 True (L2 16.84)
  2     2.5     3.9688    1.5        3.9688       True       0                 True (L2 19.46)
  3     2.5     3.9688    1.5        3.9688       True       0                 True (L2 17.31)
  4     2.5     3.9688    2.0        3.9688       True       0                 True (L2 19.39)

- Certified rho: E7 = 2.5 on EVERY seed vs CEGIS 1.8 +/- 0.245 ({2.0,2.0,1.5,1.5,2.0}, the exact
  spread the CEGIS work reported). 2.5 is the grid ceiling (== rho_target, the trained box side), the
  same convention CEGIS measured on, so E7 certifies the whole measured region on all five seeds where
  CEGIS plateaued below it. The true E7 radius may be larger; measuring past 2.5 needs a larger trained
  box, a separate question flagged for the climb, not answered here.
- Prop-2 beta: E7 = 3.9688 on every seed, identical to CEGIS (both saturate the [0,4] bisection near
  the ceiling on the rho=1.0 annulus). beta is verifier-limited, not method-limited, so parity is
  expected and correct.
- JacobianOP cross-check: analytic rho = 2.5 on all five; JacobianOP (looser) rho = 2.5 on seeds 1-4
  and 2.25 on seed 0, a looser verifier certifying a slightly smaller region, which is expected and is
  NOT a contradiction. agreement True on all five, 0 soundness contradictions across 24 boxes x 5 seeds
  (no case of one verifier's lb exceeding the other's ub). This is the soundness cross-check Cui's brief
  names, and it holds for the certified-trained net exactly as it did for the CEGIS net.
- dReal: RESTORED (2026-07-21), cross-check is THREE-WAY again with 0 contradictions. The runtime was
  never actually reinstalled and no sudo was needed: the five libs the dreal 4.21.6.2 wheel links
  (libibex.so, libClp.so.1, libClpSolver.so.1, libCoinUtils.so.3, libnlopt.so.0) were already present
  in ~/drealpkg/runlibs on the WSL box, they just were not on the default library path. Pointing
  LD_LIBRARY_PATH=/home/sehajrsinghs/drealpkg/runlibs at that dir makes `import dreal` work again on the
  dv311 venv (python 3.11, torch 2.13.0+cpu). My earlier "libs missing" diagnosis was wrong in cause:
  the libs exist, the loader path was not set. Reran the (4b) delta-unsat check on the certified-trained
  seed-0 network (lyap_certtrain_seed0.pt) over the gen-5 annulus: delta-unsat (certified) at rho=1.5 in
  0.355s AND at the full headline rho=2.5 in 0.287s, delta=1e-3, WSL2 Ubuntu 24.04. This agrees with
  analytic CROWN (certifies to 2.5) and JacobianOP (certifies to 2.25, looser), so all three independent
  verifiers agree on the certified-trained V with zero contradictions, the load-bearing credibility point
  restored. Written into results/e7_seed0.json dreal_crosscheck. dReal is run on seed 0 as the SMT
  representative, matching the baseline convention (the committed dreal_seed0_*.json were seed-0 only).
  To reproduce: LD_LIBRARY_PATH=~/drealpkg/runlibs /home/sehajrsinghs/dv311/bin/python3 on the encoding
  from experiments/dreal_baseline.py build_symbolic.
- Training cost: steps reduced from 1200 to 400 in configs/certified_train.yaml after the first full
  run showed the warm-started net converges by ~step 100 (frac_4b_verified=1.0, loss=0, cells stable
  at 18) and the remaining 1100 steps were identical no-ops. 400 leaves 4x margin. Wall-clock ~6 min
  per seed, most of it the verification and JacobianOP cross-check, not the training.

Bottom line for Prof. Cui: on the identical warm-started network, controller, seeds, and audited
verifier, certified training certifies a LARGER region than CEGIS (2.5 vs 1.8 mean) at the same
exponential rate, verifiable-by-construction rather than repaired, with the soundness cross-check
intact. The 2-D gate holds. The machinery is dimension-agnostic (SliceSpec, one config knob); the
climb is the next session, per SCALING.md.

## The 4-D climb (2026-07-22): certified training scales past where CEGIS was ever run

First rung of the dimensional climb, active_buses=[5,9], slice_dim=4, gens 5 and 9 varying together
(delta and omega of each), all other buses pinned. Warm-started the same way from lyap_seed{k}.pt,
certified training run exactly as at 2-D (config, 400 steps). The gate is now --max-dim (default 2);
4-D required passing --max-dim 4 explicitly. Every certification box is built through SliceSpec, so the
headline rho and beta come from the IDENTICAL certify_box; e7 was generalized from the 2-D-only
e4/verifier_crosscheck slice_box (which hardcoded the gen-5 dims) to route all boxes through SliceSpec.

HEADLINE, five seeds, all from the identical audited certify_box:

  seed  rho4d  beta    jacA  jacJ  contra   subdom4d  (subdom2d)  train_s
  0     2.5    3.9688  2.5   2.0   0        35        10          722
  1     2.5    3.9688  2.5   1.5   0        52        8           507
  2     2.5    3.9688  2.5   2.0   0        53        10          638
  3     2.5    3.9688  2.5   2.0   0        52        13          606
  4     2.5    3.9688  2.5   2.0   0        61        11          486

The research question was: does certified training scale past where CEGIS died, or wall out. Answer at
4-D: it SCALES CLEANLY, it does NOT wall out. Certified rho = 2.5 on all five seeds, the same grid
ceiling certified at 2-D, so no region degradation from 2-D to 4-D on this protocol. beta = 3.9688 all
seeds. The independent JacobianOP path agrees (analytic 2.5, JacobianOP looser at 1.5-2.0, never larger,
0 soundness contradictions over 24 4-D boxes x 5 seeds). dReal (seed 0, WSL) delta-unsat on the 4-D box
at rho=1.5 (0.9s) and rho=2.5 (2.1s), so the three-verifier cross-check holds at 4-D. Audit margin is
large (min F ~ +12), so the decrease is genuinely strong over the 4-D region, not a thin certificate.

Cost grew but did NOT explode, which is the honest cost story the climb is meant to expose: the input-
space BaB subdomain count for the full rho=2.5 certificate rose from ~10 (2-D) to ~35-61 (4-D), roughly
5x, and training wall-clock from ~6 min to ~10 min per seed. That is real growth but tens of subdomains,
nowhere near the subdomain explosion SCALING.md predicts. So the wall is NOT at 4-D; it is further out
(6-D+), which is the next rung. This is CEGIS-unreached territory: CEGIS (E4) was only ever run at 2-D.

One honest harness note, so it is not mistaken for a verification limit. The first 4-D attempts hard-
crashed (exit 1, no Python traceback, buffered stdout lost) after training, during the certification
phase. Isolated it: training at 4-D works, a single 4-D bound works, small BaB works, and running the
FULL measurement on a saved V in a fresh process works cleanly. The crash was CUMULATIVE MEMORY from
running training (256-cell batched BoundedModules over the 4^4 grid, optimizer, PGD graphs) and all the
measurement in one long-lived process, exhausting memory so the C++ layer (torch/auto_LiRPA) aborted.
This is a harness memory-management artifact, NOT a verification wall and NOT a property failure. Fix:
e7 now has --stage train | measure | full; at 4-D+ run train then measure as SEPARATE processes so
training memory is reclaimed before measurement (2-D stays "full", one process, and reproduces). Checked
the certify_box budget was not the cause: at rho=2.5 the trained 4-D V certifies in ~35 subdomains, far
under the 20000 cap.

Deviations/caveats, stated plainly: rho=2.5 is the grid ceiling (== trained box side), so the honest
claim is "certifies to at least 2.5 at 4-D, no degradation from 2-D", not that 2.5 is the exact 4-D
ceiling; finding the true 4-D ceiling or the actual wall needs a larger trained box, same caveat as
2-D. beta parity is verifier-limited, expected. dReal is seed-0 representative, matching the baseline
convention. Results in results/e7_4d_seed{k}.json (slice_dim=4 field), checkpoints
lyap_certtrain_4d_seed{k}.pt. HOLDING at 4-D per instruction; 6-D ([1,5,9]) is the next rung, not run.

## E8 (2026-07-28): where the certified region actually sits, and the sublevel-set discrepancy

Prof. Cui asked for the 2-D certified region plotted, and for the certified ranges of the
voltage angles and frequencies at higher dimension, so she can see the region's shape and
location and judge whether it needs shifting toward operating conditions. Added
experiments/e8_certified_region.py, which only READS committed results (e7{_4d}_seed{k}.json,
equilibrium_seed{k}.npy, lyap_certtrain{_4d}_seed{k}.pt). It re-certifies nothing and runs no
verifier, so it cannot change any claim. Outputs: static/figures/certified_region_2d.png (and
the paper/figures copy), results/certified_ranges_slice2.json, results/certified_ranges_slice4.json,
results/certified_ranges.md.

DISCREPANCY with the task brief, worth carrying to the paper discussion. The brief described the
certified region as the sublevel set {x : V(x) <= rho} intersected with an operating box, with rho
a sublevel radius. That is NOT what this pipeline certifies. SliceSpec.box builds an axis-aligned
box [x* + INNER, x* + INNER + rho] on the active coordinates, pinned at x* elsewhere, and
certify_box certifies (4b) over exactly that box. rho is a BOX SIDE LENGTH. NOTES.md already said
so in the E7 planning entry ("rho=2.0 is a BOX SIDE of the gen-5 annulus, not a V-sublevel"), but
the summary handed in had drifted back to the sublevel reading. Consequence, and it is a good one:
the certified per-variable ranges are the box's per-axis bounds, which are EXACT and sound, so no
sampled inner estimate of a sublevel set is needed anywhere. Both deliverables are labelled EXACT
on that basis. The V level curves in the figure are dense evaluation for context and are labelled
as such; nothing in the certificate rests on them.

Certified ranges, seed-invariant equilibrium, rho = 2.5 on all five seeds at both dimensions:
  delta_5  0.4589 to 2.9589 rad   (26.29 to 169.53 deg),  equilibrium 0.4089 rad (23.43 deg)
  omega_5  0.0500 to 2.5500 Hz,                            equilibrium 0
  delta_9  0.4789 to 2.9789 rad   (27.44 to 170.68 deg),  equilibrium 0.4289 rad (24.57 deg)  [4-D]
  omega_9  0.0500 to 2.5500 Hz,                            equilibrium 0                      [4-D]
All other coordinates pinned at x* with zero width, so the certified set is a 2-D or 4-D box
embedded in the 20-D state, not a 20-D region.

THE LOCATION FINDING, which is the answer to her actual question. The certified region does not
contain the operating point and does not come near it. It sits entirely on the positive-offset
side in every varying coordinate, covering frequency deviations 0.05 to 2.55 Hz while normal
operation is at omega = 0, and angles 26 to 170 deg while delta_5* is 23.4 deg. Nearly the whole
certified frequency range is past droop saturation (max_action_5 / linear_coff_5 = 0.453 Hz), so
what is certified is large-excursion behaviour under a hard-saturated controller.

Worse than a coverage gap, and this is the part that should not be softened. Dense evaluation of
the certified-trained V on the operating envelope x* +/- (0.3 rad, 0.4 Hz), the disturbance scale
e6 simulates, finds (4b) genuinely VIOLATED on 49.9% of a 1681-point grid at 2-D with max Lie
+35.98 (46.2% of 28561 points at 4-D, max Lie +56.29). Proposition 2 at the certified beta = 3.9688
is also violated there, on 46.8% of the same grid with min F = -30.29. So the trained V is not a
valid Lyapunov function on the operating neighbourhood at all, and the structural argument (Lie is
exactly 0 at x* in reduced coordinates, so strict 4b cannot hold on a region containing x*) is only
part of the story. This is dense evaluation, not verification: it certifies nothing, but the
positive Lie values it finds are genuine violations at real states. It is consistent with the E2
finding that V is not positive definite at x* (34% of directions in a 0.02 ball have V < V*).

Why: certified training optimizes the CROWN bound over the offset box and nowhere else, so V on the
operating neighbourhood is unconstrained by the loss and unmeasured by the headline rho. Shifting
the region onto operating conditions is therefore a RETRAINING question, not a re-verification one.
The target box would have to include the operating neighbourhood, under Prop 2 rather than strict
(4b) so the equilibrium is admissible, with (4a) positive definiteness enforced at x* at the same
time. Not run, not claimed to work.


## E9 (2026-07-30): retraining onto the operating neighbourhood, and what actually blocks it

E8 showed the E7 certified region sits in the wrong place. E9 is the attempt to move it: target
box CENTERED on x*, Proposition 2 instead of strict (4b), and (4a) enforced and verified on the
same region. Five seeds, 2-D gen-5 slice, warm-started from the same lyap_seed{k}.pt that E4 and
E7 start from. Results in results/e9_seed{k}.json, deep re-verification in
results/e9_deep_seed{0,2}.json, SMT leg in results/e9_dreal_seed0.json, figure
static/figures/operating_region_e9.png.

BOTTOM LINE, mixed, and it must not be rounded up. The region DID move onto the operating
neighbourhood: it is now an annulus centered on the operating point instead of a box sitting far
away in one quadrant. But it still does NOT contain the operating point, on any seed, at zero
tolerance. And the reason is not only the structural equality at x*: there are GENUINE violations
of both conditions in the innermost neighbourhood, of magnitude 2e-4 to 2e-3.

### The three changes, plus the one that was load-bearing and unplanned

1. Target box x* +/- (0.3 rad, 0.4 Hz). Those two numbers are the per-generator STANDARD
   DEVIATIONS of e6_algorithm2.py::disturbances (ang=0.3, freq=0.4 applied as ang*randn), so the
   target is the 1-sigma disturbance box. A repo scale, not a grid standard. E8 called these an
   "envelope" without saying they were sigmas; corrected here.
2. Proposition 2 instead of strict (4b). Measured, not assumed: F(x*) = -3.5e-07, i.e. exactly 0
   in float32, so strict (4b) is false on any region containing x*. The training loss and the
   verifier both use the Prop-2 graph. There is no place where one uses (4b) and the other Prop 2.
3. (4a) positive definiteness in the objective and verified over the same region.

The unplanned one. A training cell CONTAINING x* has true min F = 0, so its sound lower bound is
always <= 0 and its hinge relu(-lb) can never reach zero. That is permanent unsatisfiable pressure
competing with the terms that CAN be satisfied. Measured, not theorised: the first centered run
drove Prop 2 from -7.68 to -0.52 in 60 steps while (4a) DEGRADED from -0.105 to -0.782. Fix, both
recorded in configs/operating_region.yaml: train on the same punctured geometry the zero-tolerance
verification uses (puncture_frac=0.05), and raise w_4a from 0.5 to 1.0. After that (4a) improves
during training instead of degrading.

### The tolerance structure, which governs how every number below reads

Both certified conditions hold with EQUALITY at x*: Lie(x*) = 0 and V(x*) - V* = 0. So the true
infimum of F over any box containing x* is exactly 0, and every SOUND lower bound is <= 0. F >= 0
can NEVER be certified at zero tolerance on a region containing the equilibrium. That is the
structure of the problem, not a weakness of CROWN, and no amount of branch-and-bound removes it.
Hence two tracks, never conflated:

  Track A: F >= -eps over the full centered box. Bounds the violation. NOT a decrease certificate;
           with eps > 0 it permits Lie <= eps near x*.
  Track B: F >= 0 exactly, on the box minus a hole at x*. A real certificate. The hole size says
           how close to the operating point it reaches. SliceSpec.punctured tiles the region
           exactly (8 boxes at 2-D, 80 at 4-D; union area verified exact).

### Five seeds, E7 protocol (CROWN, min_width 0.02, 15 s budget)

  seed  A:prop2  A:4a   min-eps(prop2)  B:prop2 hole  B:4a hole  beta_max  jac  contra
  0     0.0      0.1    0.0156          0.4           0.4        0.0       ok   0
  1     0.0      1.0    0.2969          none          0.4        0.0       ok   0
  2     0.0      1.0    0.0156          0.2           0.2        0.0       ok   0
  3     0.0      0.0    0.0156          0.2           0.4        0.0       ok   0
  4     0.0      0.0    0.0156          0.2           0.2        0.0       ok   0

Spread is large ((4a) Track A ranges 0.0 to the full box; min-eps for prop2 ranges 19x), so this
is reported as a spread and never as a mean.

### The deep re-verification, which REVERSED the Track A headline on seed 0

The Track A zeros above are an artifact of the E7 protocol's budget and looser bound, NOT a
property of the trained V. Re-verified with CROWN-Optimized, min_width 0.005, 600 s. Both settings
are sound; CROWN-Optimized is simply tighter, and NOTES already records IBP -132.0 / CROWN -32.5 /
CROWN-Opt +2.0 on the E7 annulus, where only CROWN-Opt cleared zero.

                             seed 0                seed 2
                          headline / deep       headline / deep
  Track A prop2 max scale    0.0  / 1.0            0.0  / 0.0
  Track A 4a    max scale    0.1  / 1.0            1.0  / 1.0
  Track B prop2 min hole     0.4  / 0.1            0.2  / 0.1
  Track B 4a    min hole     0.4  / 0.4            0.2  / 0.1

I reported the Track A zeros as "the retrain failed" BEFORE running this probe. That reading was
wrong and is corrected here. The five-seed table is at the weaker protocol and understates the
trained V; only seeds 0 and 2 have been re-measured deep.

### Where it fails, and which kind of failure. This is the point of E9.

Seeds 0 and 2 fail differently, and neither generalises to the other. Both are genuine.

- Seed 0. Prop 2 has NO genuine violation anywhere: dense evaluation over the operating box finds
  0.000, and every Prop-2 verifier failure is verdict "unknown", never "violation". At zero
  tolerance Prop 2 certifies the operating box minus only +/- (0.03 rad, 0.04 Hz), audit margin
  +0.0027, strictly positive. What blocks seed 0 is (4a): the verifier returns verdict "violation"
  with explicit counterexamples at holes 0.05, 0.1 AND 0.2, F = -5.97e-4, -9.17e-4, -6.44e-4, so V
  dips below V* at states as far out as +/- (0.06 rad, 0.08 Hz). It certifies only once
  +/- (0.12 rad, 0.16 Hz) is removed. The JOINT zero-tolerance region is set entirely by (4a).
- Seed 2. The opposite. (4a) certifies the full box at eps=1e-3 and needs only a 0.1 hole at zero
  tolerance, but PROP 2 has a GENUINE violation inside the operating box: Track A at scale 0.1
  returns verdict "violation" with F = -1.663e-3, past the 1e-3 tolerance. Its dense diagnostic had
  already flagged this (frac_prop2_violated = 0.001, the only seed above zero). The violation lives
  INSIDE +/- (0.03, 0.04), which is why Track B still certifies at hole 0.1: removing that region
  removes the violation. Joint zero-tolerance region is the box minus +/- (0.03 rad, 0.04 Hz).

So "Prop 2 is solved on the operating neighbourhood" is TRUE for seed 0 and FALSE for seed 2. It
must not be stated unqualified. Running the second deep seed is what caught this.

The full-box Track A results at eps = 1e-3 are NOT stability certificates. On seed 0 the (4a) audit
at scale 1.0 finds V - V* = -9.19e-4: the tolerance ACCOMMODATES the genuine violation rather than
excluding it. Quoting "the full operating box certifies" without that qualifier would be false.

### Mechanism, consistent across all five seeds

At the last training step Prop 2 ends POSITIVE on the whole punctured grid on every seed (+0.017,
+0.073, +0.005, ...) while (4a) ends NEGATIVE on every seed (-0.025, -0.085, -0.027, ...). Seed 0
had (4a) at +0.012 at step 200 and -0.025 by step 249, so the two objectives are in ACTIVE TENSION,
not slow convergence. Making V decrease fast enough on a region containing the equilibrium while
keeping it positive definite there are fighting each other for this architecture and this loss.
That is the honest headline finding of E9.

### Cross-check, maintained at the E7 standard

JacobianOP agrees on all five seeds, 0 soundness contradictions over 24 boxes per seed. dReal (WSL,
delta=1e-3) on seed 0's Track B region: delta-unsat on all 8 tiles in 2.22 s, agreeing with CROWN.
Three-verifier cross-check intact on the region that certifies. experiments/e9_dreal_wsl.py is the
WSL half, needed because the Windows host has no dReal wheel and the WSL venv has no auto_LiRPA.
The puncture is REQUIRED for the SMT query to mean anything: over a region containing x* the
negation Lie + beta(V - V*) >= 0 is SATISFIED at x* itself, so dReal would return delta-sat with
the equilibrium as its model, which is the structural equality and not a counterexample.

### What this says about shifting the region, for the paper discussion

Prof. Cui asked whether additional measures are needed to shift the certified region toward
operating conditions. E9 answers: shifting it there is possible and the region is now centered on
the operating point, but the operating point itself remains uncertified, and the obstruction is no
longer only geometric. It is that neither condition is actually true in the innermost neighbourhood
for this V, with genuine violations of 2e-4 to 2e-3 depending on seed and condition. Candidate
measures, NONE run: a V that is positive definite by construction (e.g. V = |g(z)|^2 + c|z|^2, so
V - V* >= 0 is structural rather than learned), which would remove the (4a) failure mode entirely;
and a Prop-2 loss with an explicit quadratic lower envelope near x* rather than a per-cell hinge.

### Honest gaps, not papered over

- Deep re-verification run on seeds 0 and 2 only. The five-seed table is at the weaker protocol.
- beta_max is 0.0 at the E7 protocol on all five seeds and has NOT been re-measured deep. The true
  largest certifiable rate is UNKNOWN, not zero: seed 0 certifies the full box at beta_train = 1.0
  under the deep Track A, so it is at least 1.0 there. The bisection number is stale, not a result.
- dReal run on seed 0 only, matching the repo's seed-0-representative convention.
- The per-call budget was cut 45 s -> 15 s for the five-seed sweep, which is what produced the
  misleading Track A zeros. Any future sweep should use the deep settings from the start.
- 4-D has NOT been run. Holding at 2-D per instruction.


## E10 (2026-07-31): (4a) made structural, and what is left blocking the operating point

E9 ended with the two conditions in ACTIVE TENSION: on every seed the last training step had
Prop 2 positive on the whole punctured grid and (4a) negative, and the verifier returned GENUINE
counterexamples to both, of magnitude 2e-4 to 2e-3. E9's own candidate fix was a V that is
positive definite by construction. E10 builds it and answers the question it left open: with (4a)
no longer fighting Prop 2, can Prop 2 certify the operating neighbourhood on all five seeds.

    V(x) = || g(z) - g(z*) ||^2 + c || z - z* ||^2,    z = x R,    c = 0.5

Five seeds, 2-D gen-5 slice, centered box x* +/- (0.3 rad, 0.4 Hz), Prop 2 at beta_train = 1.0,
warm-started from the same lyap_seed{k}.pt that E4, E7 and E9 start from. Config
configs/pd_operating.yaml, driver experiments/e10_pd_operating.py, results
results/e10_seed{0..4}.json and results/e10_dreal.json.

### THE HEADLINE, stated precisely

Making (4a) structural removed the tension AND removed the genuine violations. Prop 2 stops
fighting it. Dense evaluation over the operating box finds frac_prop2_violated = 0.0 and
frac_4a_violated = 0.0 on ALL FIVE seeds, min Prop-2 F ranging -0.0 to +3.6e-12. E9 by contrast
had real counterexamples on the same region: (4a) at -5.97e-4, -9.17e-4 and -6.44e-4 on seed 0,
and Prop 2 at -1.663e-3 on seed 2. Those are gone.

The operating point STILL does not certify at zero tolerance, on any of the five seeds. But the
reason is no longer any genuine violation, and that is the material change from E9.

### The five seeds, all at deep settings

  seed  A:prop2  A:4a  B:prop2 hole  B:4a hole  joint  beta    jac  contra  train_s
  0      1.0     1.0      0.05         0.0      0.05   >=4.0   ok     0       836
  1      1.0     1.0      0.05         0.0      0.05   >=4.0   ok     0       669
  2      1.0     1.0      0.05         0.0      0.05   >=4.0   ok     0      2709
  3      1.0     1.0      0.05         0.0      0.05   >=4.0   ok     0       869
  4      1.0     1.0      0.05         0.0      0.05   >=4.0   ok     0       373

No spread anywhere, against E9 where Track A ranged 0.0 to 1.0 and the holes 0.2 to 0.4. Track A
and Track B keep exactly the meanings E9 defined: A bounds the violation at eps = 1e-3 and is NOT
a decrease certificate, B is F >= 0 exactly on the box minus a hole at x* and is a real one.

### THREE THINGS THAT MUST NEVER BE BLURRED

Every remaining failure in E10 is one of these, and only the first would be a defect in V.

1. GENUINE VIOLATION. The verifier returns a counterexample at a real state where the condition
   is actually false. E10 has NONE, on any seed, for either condition. E9 had several.
2. THE STRUCTURAL EQUALITY AT x*. Lie(x*) = 0 and V(x*) - V* = 0 hold exactly, so the true
   infimum of F over any box containing the equilibrium is exactly 0 and every SOUND lower bound
   is <= 0. This is inherent to any Lyapunov function at any fixed point and no sound verifier
   removes it, ever. In E10 it shows up at inner_frac 0.0 as verdict "violation" with the
   counterexample value F = -1.3e-14 to -7.6e-13 across the five seeds, i.e. the equilibrium
   itself at machine precision. Reading that verdict as a property failure would be wrong.
3. VERIFIER INCOMPLETENESS. At inner_frac 0.01 and 0.02 the verdict is "unknown", reason
   unresolved_leaves, on every seed. CROWN ran out of budget in the 0.015 to 0.02 shell around
   x*. That says nothing about whether the property holds there, and the dense diagnostic above
   found no violation in it. This is a budget question, not a statement that Prop 2 is false.

So the honest answer to E9's open question: the operating point still does not certify at zero
tolerance on any of the five seeds, but what blocks it is now the mathematically necessary
equality at the equilibrium plus a small verifier-completeness gap, not a genuine violation. That
is a materially cleaner result than E9, and it is the finding to carry to the paper.

### (4a) confirmed structural and free

Zero tolerance, FULL box INCLUDING x*, 1 subdomain, 0.2 s, on every seed. Hole 0.0. V(x*) = 0.0
exactly, frac V < 0 = 0.0, and min(V - c||zeta||^2) = 0 on four seeds and 2.3e-10 on seed 3.
This is the mechanism, not a coincidence: V is a sum of squares, so CROWN's relaxation of it is
structurally non-negative and the certified lower bound is >= 0 even on a box containing the
equilibrium. For (4a) the true infimum is 0 and the bound ATTAINS it, so lb >= -eps is satisfiable
at eps = 0. w_4a is 0.0 and the (4a) hinge is dropped from the loss entirely; lb4a is still
computed and logged every step as a check that the guarantee holds while the weights move.

### beta, reported as a lower bound with its verdict attached

beta >= 4.0 on all five seeds, limited_by = "grid_top", meaning the top of the search range
certified and NO ceiling was found. Quote it as ">= 4.0, no ceiling found", never as "= 4.0".

0.0 would have meant "no positive rate certified". It does not mean "unmeasured". That
distinction is why E9's stale beta_max = 0.0 was flagged as a stale number rather than a result,
and it stays in the write-up.

The bisection is LOAD-SENSITIVE and this is not papered over: an identical rerun of seed 0
returned 3.9375 and then 1.9375, purely because one bisection step timed out under load. Nothing
about V changed between those runs. That is why the limiting verdict is recorded alongside the
number in every JSON, and it is why the right handling is honest reporting rather than a rerun,
which would only resample the same timing noise.

### Zero-tolerance hole

Joint 0.05 on all five seeds, i.e. +/- (0.015 rad, 0.020 Hz) removed from a +/- (0.3 rad, 0.4 Hz)
box. E9's deep-verified seeds (0 and 2) both needed 0.1. Set entirely by Prop 2 now, since (4a)
needs no hole at all.

### Cross-check, three ways, held at the E7 standard

JacobianOP agrees on all five seeds (analytic max scale 1.0, JacobianOP 1.0), with 0 soundness
contradictions over 24 boxes x 5 seeds and worst gap 0.0. dReal (WSL2 Ubuntu, delta = 1e-3) on
seeds 0, 1 and 2: (4a) delta-unsat on the FULL box in 0.08 / 0.07 / 0.10 s, and Prop 2 delta-unsat
on all 8 Track B tiles in 234.4 / 44.9 / 69.5 s. Zero contradictions three ways.
experiments/dreal_baseline.py grew build_symbolic_pd as a SEPARATE encoding on purpose, so dReal
verifies the same V CROWN certifies rather than a different one.

### The cost of the PD construction, which is real

Prop 2 starts harder. Step-0 CROWN lb is -20.754 / -12.992 / -11.995 / -8.971 / -8.010 across
seeds 0 to 4, against -7.07 for the E9 form. Training absorbs it: min_lb_4b reaches -0.006 or
better and frac_4b_verified 0.945 to 0.984 on every seed. So the cost shows up in where training
starts, not in where it ends, but it is a genuine cost of the construction and is stated as one.

### PROTOCOL DEVIATION 1: the verifier is plain CROWN, not CROWN-Optimized

This departs from the instruction, and it was made by measurement on the trained seed-0 V, not by
preference. At eps = 1e-3:

  CROWN/0.005            full box VERIFIED, 174 subdomains, 55 s
  CROWN/0.01             full box unknown,  174 subdomains, 83 s
  CROWN-Optimized/0.005  QUARTER box unknown, 6 subdomains, 234 s, then native abort

Mechanism: the sum-of-squares V adds product nodes, which make alpha-optimization expensive, so
on this graph branch-and-bound DEPTH beats per-bound tightness. That is the opposite of E9, where
NOTES records CROWN-Optimized as the setting that overturned the short-budget zeros, and the
reversal is caused by the change in V, not by a change of standard. Both methods are sound, so
this trades no soundness for speed.

Consequence to record: re-running E10 "with CROWN-Optimized" is NOT a viable option on this
graph. It does not produce a tighter answer, it produces "unknown" on a quarter of the region and
then aborts. Anyone asking for that rerun should be shown this table first.

### PROTOCOL DEVIATION 2: the inner_frac grid floor was corrected mid-flight

The grid is now [0.01, 0.02, 0.05, 0.10, 0.20]. Previously 0.05 was the SMALLEST entry, so a
reported minimum hole of 0.05 was a search floor, not a measurement. Smaller holes are strictly
harder, so extending the grid downward is what turns 0.05 into a measured minimum. The 0.05 in
the table above must be read that way: 0.01 and 0.02 were tried on every seed and returned
"unknown".

### Honest gaps

- The 0.015 to 0.02 shell is UNRESOLVED, not certified and not refuted. Closing it needs either a
  bigger verification budget or a tighter bound on that shell, and neither was run.
- dReal on seeds 0, 1, 2 only, matching the repo's seed-representative convention.
- The warm start is WEAKER than E7 and E9 had, and is labelled that way rather than described as
  the same controlled comparison: the architecture changed, so the checkpoint's weights become g
  and V is a new functional of g. What is preserved is that g starts as the as-trained network
  rather than random, which the warmstart fingerprint in each JSON proves.
- Positive definiteness is in REDUCED coordinates. Any x differing from x* by a uniform shift of
  all angles and frequencies has z = z* and hence V = V*. That is the swing model's rotational
  symmetry, already documented above, and on a slice that pins the other buses it cannot occur
  except at x*.
- 4-D has NOT been run. Holding at 2-D per instruction.


## E10, annulus reading (2026-08-10): the certified region as a ring around the operating point

Prof. Cui reframed the ask after seeing E8 and E10: don't try to certify AT the equilibrium
(the equality Lie(x*)=0, V(x*)-V*=0 makes that structurally impossible for any sound verifier,
the wall E9 and E10 both hit). Certify a RING around it instead, excluding only a small
neighbourhood that convergence carries the state INTO; certifying the ring is the useful
guarantee. `experiments/e10_annulus_region.py` re-reads the already-committed E10 sweep
(`results/e10_seed{0..4}.json`, `results/e10_dreal.json`) in that framing. No verifier ran to
produce this section; every number below was already on disk. `src/slice.py::SliceSpec.punctured`
already tiles exactly this shape (a square annulus: the outer box cut into a 3x3 grid per
active-axis pair, centre cell dropped, 8 rectangular tiles), so nothing needed to be rebuilt,
only reread.

### THE RESULT: a fully certified, gap-free annulus, zero tolerance, five seeds

  seed  eps  certified  tiles   failed  margin   audit_min_F
  0     0.0  True       8/8     none    0.0      9.385e-4
  1     0.0  True       8/8     none    0.0      9.867e-4
  2     0.0  True       8/8     none    0.0      1.5243e-3
  3     0.0  True       8/8     none    0.0      1.016e-3
  4     0.0  True       8/8     none    0.0      7.517e-4

Every seed certifies all 8 tiles at eps=0, no failed or unknown tiles, positive audit margin on
every seed. Geometry, seed-invariant: outer boundary x* +/- (0.3 rad, 0.4 Hz), inner excluded
neighbourhood x* +/- (0.015 rad, 0.020 Hz) -- physically, delta_5 in [0.1089, 0.7089] rad (6.24
to 40.62 deg) and omega_5 in [-0.400, 0.400] Hz at the outer edge, and +/-0.86 deg / +/-0.02 Hz
excluded at the centre. (4a) needs NO exclusion: it certifies the FULL box, including x* itself,
at eps=0 on all five seeds (the same `track_b.cond_4a` sweep entry E10 already reported). So the
excluded neighbourhood is entirely Prop-2-driven; (4a) contributes nothing to it.

Also worth stating plainly: the whole ring sits inside LINEAR, unsaturated droop -- outer
boundary +/-0.4 Hz against saturation at 0.453 Hz (gen 5). Unlike E8's offset box, this region
is inside the controller's normal operating regime, not past it.

### Why 0.05 is a measured minimum, not an arbitrary choice

The Track B sweep already in `results/e10_seed{0..4}.json` tried inner_frac 0.01 and 0.02 before
0.05. Both return verdict "unknown" on exactly one of the eight tiles, on every seed -- the
CROWN-incompleteness shell already on record from E10. At 0.05 there is no unknown tile on any
seed, and the certified margin is comfortably positive (audit_min_F 7.5e-4 to 1.5e-3), not
borderline. So 0.05 is the smallest hole in the tested grid that clears the incompleteness shell
entirely, with margin, on every seed -- a measured minimum, not an arbitrary round number.

### Three-verifier status, stated precisely, not blurred

CROWN certifies the ring directly (the table above). dReal (WSL2, delta=1e-3) confirms
delta-unsat on the SAME 8 tiles, tile-exact, on seeds 0/1/2 (E10's own dReal run never covered
seeds 3/4). JacobianOP agrees on all five seeds, 0 contradictions, but its 24-box soundness scan
samples RANDOM sub-boxes across the full centered box, not the exact 8-tile Track B partition, so
it is general corroboration of CROWN's soundness on this V, not a tile-exact replication the way
dReal is. This distinction matters and is stated exactly here rather than folded into "three
verifiers agree."

### Artifacts

`static/figures/annulus_region_e10.png` (+ `paper/figures/`): the ring (yellow) around the
equilibrium (star) with the excluded neighbourhood (blue) and a zoomed inset, since the excluded
region is only 5% of the outer half-width and would otherwise be a barely-visible dot at full
scale. `results/annulus_e10_report.md`: the full per-seed table this section summarizes, plus
the dReal and JacobianOP breakdowns.

### Honest gaps

- Shape is a SQUARE annulus (what SliceSpec.punctured actually tiles and what CROWN actually
  certified), not a circular ring; drawn and reported as such rather than approximated as round.
- dReal ran on seeds 0-2 only, matching E10's own seed-representative convention; seeds 3 and 4
  have CROWN + JacobianOP only, no SMT cross-check.
- This is a rereading of an existing result, not a new verification run. Everything here was
  already true when E10 was written; it had not yet been read in the annulus framing.
- 2-D only. No claim made here about 4-D; see E11 for that, separately -- now resolved, and it
  is not a clean result.


## E11 (2026-08-10 to 2026-08-12, COMPLETE): the 4-D rung, and the clean 2-D annulus does not
## extend to it

E10 and its annulus reading held at 2-D: a fully certified, gap-free ring around the operating
point, zero tolerance, five seeds, no genuine violations anywhere. E11 asks the same question one
rung up, gens 5 and 9 together, same V form, same centered box, same Proposition 2, same warm
start, same verifier protocol (`configs/pd_operating_4d.yaml`, driver
`experiments/e11_pd_operating_4d.py`, results `results/e11_seed{0..4}.json`). All five seeds are
now trained, measured, and (four of five) method-rechecked. This entry replaces the earlier
"in progress" version of itself; the run behind it is finished, not partial.

### THE HEADLINE: (4a) is clean, Prop-2 genuinely fails, five seeds, consistently

  seed  min Prop-2 F (dense)  frac violated  4a violated  beta_max  Track B hole
  0     -0.05043              0.46%          0.0          0.0       none (nothing certifies)
  1     -0.05362              0.39%          0.0          0.0       none
  2     -0.04738              0.26%          0.0          0.0       none
  3     -0.05008              0.28%          0.0          0.0       none
  4     -0.05664              0.55%          0.0          0.0       none

(4a) structural positive-definiteness holds PERFECTLY on all five seeds: `frac_4a_violated = 0.0`,
and the full box including x* itself certifies at zero tolerance on every seed, exactly as at
2-D. This is not a surprise -- V is a sum of squares in reduced coordinates, so the guarantee is a
property of V's algebraic form, not of how many coordinates vary -- but it is now MEASURED at
4-D, not inferred, on all five seeds.

Proposition 2 genuinely fails on all five seeds. This is the headline, and it must not be
softened. No tested hole up to 20% of the box (`inner_frac` up to 0.20, five times the 2-D box's
certifying hole) clears it on any seed. `beta_max = 0.0` on every seed, against >=4.0 at 2-D --
even the loosest tested decrease rate does not confidently certify. Dense evaluation finds min F
in a tight band, -0.047 to -0.057 across all five seeds, comparable in magnitude to the deepest
genuine violations E9 found at 2-D before the structural fix (there: -6e-4 to -1.7e-3 -- so the
4-D violation here is roughly 30 to 100x deeper, not a marginal miss).

### This is a genuine violation, not a budget or incompleteness artifact

Three independent pieces of evidence rule out "just needs more verifier budget":
1. Explicit counterexamples with real, negative F values at every tested hole, not just
   "unknown" verdicts (e.g. seed 1 at inner_frac 0.01: verdict "violation", F_at_ce = -0.0438).
2. `method_recheck_4d` -- the same CROWN-vs-CROWN-Optimized comparison E10 ran at 2-D -- was
   re-run at 4-D on seeds 1 through 4 (seed 0's first measure attempt crashed before reaching this
   supplementary check; its core Track A/B/beta/Jacobian/dense result is complete and unaffected).
   On all four, `still_holds: false`: NEITHER plain CROWN nor CROWN-Optimized certifies within
   budget. Two settings agreeing on failure is stronger evidence than either alone.
3. The magnitude is consistent across all five seeds to within about 20% (-0.047 to -0.057), which
   is the signature of a real property of this V and this dimension, not of five independent
   verifier near-misses.

### Where the violation actually lives: a genuinely 4-D effect, not visible on either axis alone

`experiments/e11_4d_violation_region.py` (pure readout of the committed seed-0 checkpoint, no
verifier call) makes this concrete. Pinning gen 9 at its equilibrium and sweeping only the gen-5
plane -- the obvious plot, and the one that matches the 2-D figures -- finds min F = +0.0003,
i.e. NO violation visible on that slice; it would have looked clean. Only when gen 9 is also let
range over its own box does the violation appear: min F = -0.0476, matching the dense-diagnostic
number, at a point requiring BOTH delta_5 and delta_9 to move together (delta_9 = 0.129 rad away
from equilibrium at the worst point found). So this is not a defect visible generator-by-generator;
it is an interaction the 2-D slice structurally cannot see. Figure:
`static/figures/e11_4d_violation_region.png`. Full numbers: `results/e11_4d_violation_report.md`.

### Infrastructure built to get here, kept because it is now load-bearing

This run needed resumable training and measurement, because this host killed the 4-D pipeline
repeatedly and unpredictably (rc=143, rc=130, rc=1, and total-process-tree deaths with no exit
code logged at all, at intervals from under a minute to several hours, cause never fully pinned
down -- ruled out: OOM/crash signatures in Windows Event Log, a fixed harness timeout, and a
single root cause, since both a Bash-tool background job AND a fully independent WMI-launched
process died the same way). `src/certified_train.py::train()` now checkpoints every
`checkpoint_every` steps (weights, optimizer state, cell partition, plateau state, PGD generator
state) when `resume_path` and `checkpoint_every` are both passed; verified bit-identical on a
crash-injection smoke test (interrupted run vs. uninterrupted run: max weight diff 0.0).
`experiments/e10_pd_operating.py::measure_stage` similarly checkpoints each of its 7 independent
verifier blocks (Track A x2, Track B x2, beta, Jacobian, dense) to a resume JSON when
`resume_path` is given. Both are opt-in (off unless explicitly wired), so E7/E9/E10/2-D-E11
reproduce bit-for-bit; `configs/pd_operating.yaml` (2-D) never sets `checkpoint_every`.
`experiments/run_e11_all.sh` retries each stage from its checkpoint (40 attempts train, 5
measure) and skips stages whose output already exists, checked BOTH before the retry loop and
inside it (a measure crash after the core write but before the supplementary
`method_recheck_4d` step, as happened to seed 0, must not trigger a wasteful full re-run). A
Scheduled-Task watchdog (`experiments/e11_watchdog.ps1`) automated relaunching when the whole
process tree died; it worked reliably for stretches, appeared to stop firing correctly for over an
hour at one point (cause not diagnosed -- manual relaunches worked throughout), and was deleted
once all five seeds completed. None of this changes any certified number; it is why the numbers
above exist at all.

### Honest gaps

- Seed 0 is missing `method_recheck_4d` (its first measure attempt crashed during that
  supplementary step, after the core Track A/B/beta/Jacobian/dense result had already been
  written and saved). The core result is complete and valid on all five seeds; the
  CROWN-vs-CROWN-Optimized cross-check is confirmed on four of five (1-4), not five of five.
  Not re-run, to avoid burning another ~70 minutes reproducing an already-valid core result for a
  supplementary check.
- The 4-D violation-location figure is seed 0 only, and is dense evaluation (a worst-case
  projection over a grid), not a certificate: it is a real, existence-witness lower bound on how
  bad F gets, not an exhaustive map of the violation region's exact shape.
- No attempt made to fix the 4-D violation the way E9->E10 fixed the 2-D one. Whether a different
  target region, a different V capacity, or a different construction would close this gap is an
  open question, not addressed here.
- What is carried forward from the DISCARDED first 4-D attempt
  (`results/_discarded_e11_confounded/`): that run trained with max_cells=256 against a 624-cell
  initial grid, so training-time branch-and-bound silently never ran, and its Prop-2 findings were
  disqualified for that reason (see `WHY_DISCARDED.txt`). Its (4a) result was real and is the same
  result reconfirmed here. The current run used max_cells=2048 with `require_splitting=true`,
  which converts that specific failure mode into a loud error rather than a silent one, and it did
  not recur.
