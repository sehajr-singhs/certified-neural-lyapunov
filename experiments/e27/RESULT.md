# E27: stress tests of the delay-tolerant wide-area controller vs droop

Every number below is read from `results/e27/summary.json` (built by `python experiments/e27/summarize.py` from the
per-run files named in each table) unless another file is named next to it.

## Controller and what "proved" means

Gain: `results/e27/kn24_kaggle/wn_kn24_q0.02_K.npy`, the gain-norm-bounded design (E22_KNORM=24, E22_QMIN=0.02,
E22_KMAX=1000, E22_D=0.7, E22_W=4), re-synthesized and interval-proved on Kaggle (kernel cnl-e22-kn24-q002, 119/119
Cholesky pivots, logdet -32.31, `wn_kn24_q0.02.json`). It differs from `results/e25/kn24_q0.02_K.npy` by at most 1e-3
per entry (max entry 34.0). On the nominal grid (that run): worst-bus simulated CCT 406 ms, proved 42 ms on the
uniform synthesis boxes; with 100 ms PMU latency worst 363 ms, with 250 ms the loop is unstable (worst 15 ms).

Two ways to run the wide-area term after an event that moves the equilibrium (line trip, load step):

* **wa_wo (washout, the realistic one).** u = sat(c w + y - z), y = K e, z' = (y - z)/Tw, Tw = 5 s. Any constant part of
  K e is removed, so every equilibrium is exactly droop's (like a PSS). The certificate includes the 10 washout states:
  29 states, 129 x 129 interval-checked S-procedure matrix (`experiments/e27/wcert.py`). beta = 0.1 is infeasible with
  the washout (the slowest closed-loop mode is about -0.06 /s at Tw = 5 s and -0.03 /s at Tw = 10 s, local
  linearization), so washout certificates use beta = 0.02.
* **wa_ref (reference updated).** No washout, K e measured against the post-event equilibrium from the instant of the
  event. This ASSUMES the reference is updated (the controller knows the post-event operating point). 19 states, the
  E22 certificate with K fixed. For bus faults with no topology change both references coincide.

Baselines: droop (K = 0; certificates at beta 0.1 and 0.02, the better one per case kept), and the full gain
`results/e22/wa_k60_d0.5_w4_K.npy` in the same two variants (k60_wo, k60_ref). K60 is simulated without latency only
(it loses stability at 48 ms, E22c).

Proved CCT: for every post-event system and controller a certificate with K fixed is synthesized with adaptive boxes
(cct_lines.py style, 8 growth steps) and every accepted step is proved in interval arithmetic (all pivots positive, P > 0,
every box). Proved CCT = first exit of the fault-on trajectory (deviation from the post-event equilibrium, washout states
included) from {V <= 1}. -1 ms means the pre-fault state is already outside the post-event set.
Load steps use a point-constrained certificate (the set must contain the pre-step deviation, 5 box configurations
tried, interval-proved), so "proved" there is "some certificate in the class contains the pre-step state".

Simulation (`experiments/e27/wsim.py`): classical NE39, RK4 1 ms, CCT by 10 ms then 1 ms bisection as cct_wa.py. Stable:
without washout 20 s and |e~| < 1e-3 (E16/E22 criterion); with washout 40 s and |e~| < 1e-2, or still in the slow linear
tail (|e~| < 0.05 and the deviation norm shrank 10% over the last 10 s). The first run used only the 40 s / 1e-2 test and
misread slow but converging washout cases as unstable (a 300 MW step with k60_wo is at |e~| 0.016 at 40 s and 0.0025 at
120 s); all washout rows were re-simulated with the fixed test (`*_wofix.json`, proofs kept from the first run). PMU
latency: 50 Hz sampling, 100 ms delivery delay, sample-and-hold, as E22c; the local droop term is instantaneous. The
droop simulator reproduces the E18 droop CCTs of all 10 trips exactly.

## 1. N-1: the 10 worst line trips (sources: n1.json, n1_wofix.json, e16/cct_lines_b0.1_*.json)

Simulated CCT / with 100 ms latency / proved CCT, in ms.

| trip | droop sim | droop proved (E16) | wa_wo sim / 100 ms / proved | wa_ref sim / 100 ms / proved | k60_ref sim / proved | k60_wo sim |
|---|---|---|---|---|---|---|
| fault 29, trip 28-29 | 295 | 123 (135) | 409 / 361 / -1 | 410 / 363 / 212 | 483 / 260 | 0 |
| fault 29, trip 26-29 | 305 | 119 (129) | 412 / 364 / -1 | 413 / 366 / 203 | 489 / 247 | 0 |
| fault 26, trip 26-29 | 390 | 102 (122) | 522 / 449 / -1 | 522 / 449 / 222 | 626 / 290 | 0 |
| fault 28, trip 28-29 | 399 | 153 (168) | 665 / 541 / -1 | 667 / 543 / 315 | 912 / 404 | 0 |
| fault 26, trip 26-28 | 403 | 138 (124) | 528 / 455 / -1 | 528 / 455 / 213 | 634 / 279 | 0 |
| fault 26, trip 25-26 | 418 | 125 (125) | 531 / 457 / 98 | 530 / 456 / 190 | 638 / 236 | 481 |
| fault 28, trip 26-28 | 430 | 177 (162) | 678 / 554 / -1 | 678 / 554 / 282 | 932 / 356 | 0 |
| fault 26, trip 26-27 | 444 | 130 (127) | 544 / 471 / 109 | 542 / 469 / 177 | 649 / 248 | 598 |
| fault 6, trip 6-11 | 474 | 130 (118) | 507 / 473 / 105 | 507 / 473 / 162 | 557 / 188 | 521 |
| fault 25, trip 25-26 | 495 | 125 (123) | 578 / 502 / 110 | 577 / 501 / 173 | 591 / 196 | 598 |

* Worst trip, simulated: droop 295, wa_wo 409, wa_ref 410, k60_ref 483 ms. With 100 ms latency wa_wo 361, wa_ref 363
  (droop has no PMU input: 295). Longer than droop on 10/10 trips without latency and 9/10 with it (0 shorter; the
  tenth, trip 6-11, is within 1 ms).
* Proved, reference-updated: worst 162 ms vs droop 102 ms (E16's adaptive certificates: 118 ms), median 207.5 vs 127.5.
  k60_ref: worst 188 ms.
* Proved, washout: 98 to 110 ms on the 4 trips that move the equilibrium least; on the other 6 the pre-fault state is
  outside the post-trip set (-1). The washout state starts at z~ = K (x_pre - x_post), which is large for a big K, and the
  29-state certificate cannot contain it. So with the realistic washout the N-1 proof is WORSE than droop's.
* k60_wo (full gain with washout) fails 6 trips at any clearing time. Checked for trip 28-29 with no fault at all
  (/tmp check, not in a result file): it does not lose synchronism, but z~ starts near 16 and decays at about 0.013 /s,
  |e~| is still 0.17 rad at 40 s and 0.08 at 100 s, so it counts as not settled. A large gain behind a washout is a bad
  idea after topology changes; the norm-bounded kn24 does not have this problem.

## 2. Data-center load steps (sources: load.json, load_wofix.json, e16/load_step_droop_b0.1_*.json)

16 buses, constant-impedance load added at t = 0, pre-step state = pre-step equilibrium (washout settled, z = 0).
Count of buses (of 16) proved / surviving in simulation / surviving with 100 ms latency.

| step MW | droop proved / sim | wa_wo proved / sim / 100 ms | wa_ref proved / sim / 100 ms | k60_wo sim | k60_ref sim |
|---|---|---|---|---|---|
| 300 | 16 / 16 | 0 / 16 / 16 | 16 / 16 / 16 | 15 | 16 |
| 600 | 0 / 16 | not tried / 16 / 16 | 10 / 16 / 16 | 13 | 16 |
| 1000 | not tried / 16 | not tried / 16 / 16 | 0 of 10 tried / 16 / 16 | 12 | 16 |
| 1500 | not tried / 16 | not tried / 16 / 16 | not tried / 16 / 16 | 8 | 16 |
| 2000 (sim only) | 16 | 16 / 16 | 16 / 16 | 4 | 16 |
| 3000 (sim only) | 13 | 16 / 16 | 16 / 16 | 2 | 16 |

"not tried": the proof ladder stops at the first unproved step of each bus (as load_step.py).

* Largest proved step: droop 300 MW at all 16 buses (same as E16o); wa_ref 600 MW at 10 buses (3, 4, 7, 8, 15, 18, 25,
  26, 27, 28) and 300 MW at the other 6; wa_wo 0 (not even 300 MW). k60 variants were not proof-tested.
* Steady state: the washout is the choice we recommend for operation (post-step equilibrium = droop's, no reference
  needed), but its proof fails for the same reason as in N-1: the washout state starts at K times the equilibrium shift.
  The 600 MW proofs exist only under the reference-updated assumption.
* Simulation: wa_wo and wa_ref survive every step up to 3000 MW at every bus, with and without 100 ms latency; droop
  loses 3 buses at 3000 MW (3, 8, 25). k60_wo loses many buses from 300 MW up (same slow saturated washout tail as N-1).

## 3. Low inertia, kappa = 0.7, 39 bus faults (sources: kappa.json, kappa_wofix.json, e16/cct_bus_k0.7.json)

Certificates at kappa = 0.7 (inertia fixed, not the robust-range certificate of E16i): droop logdet -10.68 (beta 0.02),
wa_ref -13.54, k60_ref -11.91, wa_wo -35.96, k60_wo -32.89 (projections onto the 19 swing states; all interval-proved).

| controller | worst sim | median sim | worst proved | median proved | worst sim, 100 ms | vs droop sim (longer / shorter) | vs droop, 100 ms |
|---|---|---|---|---|---|---|---|
| droop | 295 | 620 | 75 | 126 | (295) | | |
| wa_wo | 348 | 659 | 43 | 81 | 317 | 22 / 2 | 6 / 17 |
| wa_ref (= no washout here) | 348 | 658 | 100 | 174 | 316 | 22 / 2 | 6 / 17 |
| k60_wo | 367 | 748 | 40 | 75 | not run | 24 / 0 | |
| k60_ref | 400 | 791 | 150 | 239 | not run | 24 / 0 | |

(ms; 15 of 39 buses are capped at 1 s for droop and both kn24 variants.) E16i's robust droop certificate (valid for
kappa in [0.7, 1.3]) gives 32 ms worst.

* Without latency the wide-area design keeps its win at low inertia: worst bus 295 -> 348 ms, proved worst 75 -> 100 ms
  (reference variant; at kappa 0.7 the bus faults do not move the equilibrium, so this IS the deployed no-washout
  controller). Per bus the proved CCT is longer than droop's on 36 of 39 buses and shorter on 3.
* With 100 ms latency the worst bus is still better than droop (316 vs 295 ms), but 17 of 39 buses get SHORTER clearing
  times than droop (6 longer). The same happens at nominal inertia in the E22 run (100 ms: 16 shorter, 8 longer than
  droop, `kn24_kaggle/cctdelay_wn_kn24_q0.02_tau100.json` vs `results/e22/cct_wa_k0_d0.5_w4.json`). So "beats droop at
  100 ms" holds for the worst bus, not per bus.
* With the washout the proved CCT drops below droop's on all 39 buses (worst 43 vs 75 ms): the 29-state set is much
  smaller in the swing coordinates (logdet -35.96 vs -13.54).

## 4. Neural residual (sources: res_gamma.json, res27_train.json, res27_eval_*.json)

PENDING (kernel cnl-e27-res).

## Limits

* Classical model only (no ANDES full-order check of these stress tests).
* The washout certificate is the honest one for operation and it is weak: it proves nothing for load steps and only 4
  of 10 trips. The strong N-1 and load-step proofs need the reference-updated assumption.
* The delay is only simulated; no certificate here covers latency (E26 works on that).
* Latency simulation uses one PMU model (50 Hz, fixed 100 ms delay, hold), no jitter or packet loss other than the
  dropout test.
* The stability test with washout accepts slow tails by a decrease test at 40 s, not by a proof.
* N-1 proofs: post-trip certificates use K fixed and adaptive boxes with at most 8 growth steps; more steps or
  point-constrained (tailored) certificates could raise all proved numbers, droop's included.
