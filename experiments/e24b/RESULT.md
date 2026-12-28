# E24b: shipped-xd2 failures in ANDES, and the wide-area controller with PMU latency in ANDES full order

Status (Dec 28, 09:50): task 1 done (pass 1, 48 jobs; pass 2, 24 jobs). Step-refinement check of the E20/E24 headline
done. Task 2 done for the gain-norm-bounded design kn24 (4 latencies, 39 buses each). wr a0.2 is running (Kaggle kernel
cnl-e24b-wr); K60 with latency is waiting for a Kaggle session (the account is at Kaggle's 5-session batch CPU limit).
Everything below comes from results/e24b/xd2.json and results/e24b/summary.json (built by experiments/e24b/summarize.py
from the jsonl files).

Headlines:
- The four E20 shipped-data failures are an integration artefact (trapezoidal rule at dt 1/120 on a stiff subtransient
  mode). Converged, all four buses are stable at the beta 1 certified CCT, and 30, 33, 34 at beta 0.1. Bus 38 at beta 0.1
  (132 ms) sits on the true CCT: 130.5 to 136.8 ms across converged runs.
- The E24 headline holds under step refinement: worst bus 38 droop 286.6 / 287.2 / 287.2 ms and K60 408.5 / 413.3 /
  416.6 ms at dt 1/120 / 1/240 / 1/480; K60 safe at its certified CCT at all 7 tested buses at both finer steps.
- kn24 through a 50 Hz PMU: worst bus 356, 333, 323, 323 ms at 0, 50, 100, 150 ms latency vs droop 287; 39/39 stable at
  its proved certified CCT at every latency.

## Task 1: are the E20 job "full" failures numerical or real?

E20 (job "full": MATPOWER case39 + the ANDES-shipped GENROU/IEEEX1/IEEEST/TGOV1N data, Sn = 1000 MVA, shipped xd2) found
35/39 stable at the beta 0.1 certified CCT, failing at buses 30, 33, 34, 38 (ANDES CCT 17 ms at 33, 34, 38). All four
are generator terminal buses (machines 1, 4, 5, 9), and all four machines have xd2 far below xl (machine base: 0.0079 vs
0.125, 0.0080 vs 0.295, 0.0057 vs 0.54, 0.0117 vs 0.298).

Same bisection and criterion as E20 ([0, 1 s], 2 ms, experiments/e20/sim.judge). ANDES CCT in ms, and stability when
cleared at the beta 1 / beta 0.1 certified CCTs (1 = stable):

| variant | bus 30 | bus 33 | bus 34 | bus 38 |
|---|---|---|---|---|
| base (shipped, dt 1/120, Newton tol 1e-4, E20 fix) | 277.8 (1/0) | 17.1 (0/0) | 16.1 (0/0) | 16.9 (0/0) |
| dt 1/240 | 639.6 (1/1) | 316.9 (1/1) | 268.4 (1/1) | 185.6 (1/1) |
| dt 1/480 | 643.6 (1/1) | 253.6 (1/1) | 330.0 (1/1) | 147.8 (1/1) |
| dt 1/960 | 648.8 (1/1) | 236.6 (1/1) | 232.4 (1/1) | 138.4 (1/1) |
| dt 1/1920 | 647.5 (1/1) | 231.6 (1/1) | 209.7 (1/1) | 136.8 (1/1) |
| backward Euler, dt 1/120 | 658.0 (1/1) | 226.8 (1/1) | 199.1 (1/1) | 130.5 (1/0) |
| backward Euler, dt 1/480 | 648.8 (1/1) | 226.8 (1/1) | 200.4 (1/1) | 132.0 (1/1) |
| tight Newton (tol 1e-7, 50 it, full Newton), dt 1/120 | 279.2 (1/0) | 76.1 (0/0) | 16.1 (0/0) | 354.8 (1/1) |
| dt 1/480 + tight Newton | 643.6 (1/1) | 253.6 (1/1) | 327.4 (1/1) | 147.8 (1/1) |
| stock ANDES clearance (fix off), dt 1/120 | 243.8 (1/0) | 32.8 (0/0) | 16.1 (0/0) | 1.3 (0/0) |
| fix off, dt 1/480 | 112.5 (0/0) | 253.6 (1/1) | 54.8 (0/0) | 149.4 (1/1) |
| shipped xd2, ra = 0, dt 1/120 | 621.1 (1/1) | 217.0 (1/1) | 197.7 (1/1) | 124.4 (1/0) |
| xd2 = 0.5 x'd, dt 1/120 | 630.3 (1/1) | 221.9 (1/1) | 199.1 (1/1) | 130.5 (1/0) |
| xd2 = 0.5 x'd, dt 1/480 | 630.3 (1/1) | 221.9 (1/1) | 199.1 (1/1) | 130.5 (1/0) |
| xd2 = 0.6 x'd | 626.3 (1/1) | 221.9 (1/1) | 199.1 (1/1) | 132.0 (1/1) |
| xd2 = 0.75 x'd (the E20/E24 choice) | 617.2 (1/1) | 223.1 (1/1) | 200.4 (1/1) | 133.6 (1/1) |
| xd2 = 0.75 x'd, dt 1/480 | 617.2 (1/1) | 223.1 (1/1) | 200.4 (1/1) | 132.0 (1/1) |
| xd2 = 0.9 x'd | 609.3 (1/1) | 223.1 (1/1) | 201.7 (1/1) | 135.2 (1/1) |

Certified CCTs: beta 0.1 = 324, 150, 187, 132 ms and beta 1 = 150, 84, 103, 83 ms at buses 30, 33, 34, 38.

What drives the failure (diagnostics at the beta 0.1 run, faulted machine during the fault):

- With the shipped xd2 the faulted machine carries a stator current of 740 to 1146 pu (100 MVA base) at fault inception,
  against 13 to 69 pu with xd2 = 0.5 to 0.9 x'd. Its electrical torque during the fault is 99.9 to 100% stator loss
  ra I^2. At dt 1/120 that loss averages 1.8 to 15.9 times the pre-fault mechanical torque, so the machine DECELERATES
  during its own terminal fault (to -8.08 Hz at bus 34) and slips backwards (machine 5 at -186 deg from its pre-fault
  position relative to the centre of inertia). With ra = 0 or any xd2 fraction tested, the mean torque is 0 to 0.08 times
  tm and the machine accelerates, as it must.
- The braking is step-size dependent: the mean fault torque over tm at bus 34 is 15.9 (1/120), 2.5 (1/240), 0.78
  (1/480). The peak current is the same at every step size; what changes is how long it lasts. My reading (not proved):
  xd2 << xl puts a very fast, very large subtransient current mode in the model, and the trapezoidal rule (A-stable but
  not L-stable) does not damp a mode much faster than the step; it rings instead of decaying, keeping I^2 ra high.
  Pass 2 supports this: the trapezoidal CCTs drift down with the step toward the backward Euler (L-stable) values, and
  backward Euler at 1/120 is already within 0 to 9.2 ms of backward Euler at 1/480 (bus 34: 199.1 vs 200.4; bus 38: 130.5
  vs 132.0). The mean fault torque over tm keeps falling with the step (bus 34: 15.9, 2.5, 0.78, 0.27, 0.11 at 1/120 to
  1/1920), so the residual braking at 1/480 was also mostly numerical.
- The farthest machine at the worst instant is the faulted machine itself at buses 30, 33, 34 under the shipped base run
  (machines 1, 4, 5) and machine 9 at bus 38; with corrected data it is machine 9, 5, 5, 9 (ahead, 41 to 102 deg).
- Exciter limits: the faulted machine's regulator hits its upper limit (VRMAX v) in every variant, shipped and corrected,
  stable or not (machines 1; 4 and 5; 5; 9). Exciter limiting is therefore not what separates stable from unstable.
- xd2 < xl itself: GENROU computes gd1 = (xd2 - xl)/(xd1 - xl), which is negative for 9 of the 10 shipped machines
  (ANDES flags this at init). The 0.5 x'd case still has xd2 < xl on machines 4 and 9 (0.218 vs 0.295, 0.285 vs 0.298)
  and behaves like the other fractions, so the problem is the size of xd2 (current magnitude), not the sign of gd1 alone.

Answers:

- (a) Numerical. All four failures at both certified CCTs disappear at every step from 1/240 down to 1/1920 and with
  backward Euler at 1/480 (8/8 stable each). Newton settings matter only at the coarse step (tight Newton at 1/120 moves
  bus 38 from 16.9 to 354.8 ms, bus 34 not at all; at 1/480 tight and loose agree within 2.6 ms). So E20's 35/39 is an
  artefact of the trapezoidal rule at 1/120 s on the shipped data. The shipped-data CCT converges slowly and not
  monotonically in the step (bus 34: 16.1, 268.4, 330.0, 232.4, 209.7 ms from 1/120 to 1/1920); 1/1920 is still 5 to
  9 ms above backward Euler at 1/480 at buses 33, 34, 38 (231.6 vs 226.8, 209.7 vs 200.4, 136.8 vs 132.0).
- The E20 clearance fix matters even at fine step: with stock clearance at 1/480, buses 30 and 34 fail at both certified
  CCTs (bus 34 by solver stop). At bus 38, stock clearance at 1/120 gives a CCT of 1.3 ms with spurious_clear set.
- (b) Once integrated accurately, the shipped xd2 and the corrected values give almost the same CCT: backward Euler at
  1/480 with shipped data vs xd2 = 0.5 to 0.9 x'd differs by 18 to 40 ms at bus 30 (648.8 vs 609.3 to 630.3) and by at most 5 ms at buses 33, 34,
  38. The corrected data are step-converged at 1/120 (1/120 vs 1/480 identical at 30, 33, 34; 1.6 ms at bus 38 for
  0.75 x'd). Buses 30, 33, 34 are stable at both certified CCTs for every xd2 fraction. Bus 38 is stable at beta 1 for
  every variant, and at beta 0.1 (132 ms) from 0.6 x'd up, not at 0.5 x'd (CCT 130.5 ms at both 1/120 and 1/480) and
  not with shipped xd2 and ra = 0 (124.4 ms, 1/120 only).
- (c) What is real: one marginal case. At bus 38 the classical-model beta 0.1 certified CCT (132 ms) is at the edge of
  the full-order CCT, which is 130.5 to 136.8 ms across the converged variants (shipped data, backward Euler 132.0;
  0.5 x'd 130.5; 0.75 x'd 132.0 at 1/480). That is a full-order model effect, not a numerical one, but it is within 2 ms
  bisection tolerance of the certificate for the E20/E24 data choice. Everything else in the E20 "full" failures is
  numerical. The deceleration E20 called "non-physical terminal-fault behaviour" is also numerical: at 1/1920 every
  faulted machine accelerates during its fault (+0.42 to +0.93 Hz at clearing).

### Step refinement of the E20/E24 headline (droop job, xd2 = 0.75 x'd)

experiments/e24b/run_dt.py: the E24 co-simulation unchanged except the ANDES step (which is also the hold of K e).
Buses 38, 29, 33, 31, 16, 19, 25 (the 7 worst), CCT in ms at dt 1/120 (E24) / 1/240 / 1/480:

| bus | droop | K60 wide-area | K60 safe at cert_cct_s |
|---|---|---|---|
| 38 | 286.6 / 287.2 / 287.2 | 408.5 / 413.3 / 416.6 | yes / yes / yes |
| 29 | 312.2 / 311.5 / 311.5 | 437.5 / 443.9 / 447.2 | yes / yes / yes |
| 33 | 382.8 / 382.8 / 382.8 | 438.0 / 442.8 / 444.5 | yes / yes / yes |
| 31 | 480.5 / 478.6 / 478.6 | 609.4 / 615.7 / 618.9 | yes / yes / yes |
| 16 | 481.2 / 480.5 / 480.5 | 623.9 / 628.8 / 632.2 | yes / yes / yes |
| 19 | 409.3 / 410.2 / 410.2 | 479.3 / 484.3 / 485.9 | yes / yes / yes |
| 25 | 411.3 / 412.2 / 412.2 | 509.1 / 513.9 / 515.5 | yes / yes / yes |

- Droop moves by at most 1.9 ms (inside the 2 ms bisection tolerance); 1/240 and 1/480 agree exactly.
- K60 gains 4.8 to 9.7 ms when the step is refined: the hold of K e shortens with the step, as in the E24 classical
  check. So E24's 1/120 numbers are slightly pessimistic for the wide-area controller, and the headline
  286.6 -> 408.5 ms becomes 287.2 -> 416.6 ms at 1/480. No non-monotone bisection.
- Safety: 7/7 stable at the K60 certified CCT at both finer steps. The other 32 buses were not rerun.

## Task 2: wide-area controller through a 50 Hz PMU with latency, ANDES full order

Model (experiments/e24b/cosim_pmu.py, on a verbatim copy of experiments/e24/cosim.py): E20 "droop" system
(xd2 = 0.75 x'd); u = sat(c w(t) + K e(t_j)) with t_j the latest PMU sample (every 20 ms, GENROU angles and speeds)
such that t_j + tau <= t; the local droop term stays instantaneous. The ANDES step (1/120 s, as E24) is cut so steps
start exactly at every sample and delivery instant; max recorded skew 3.6e-15 s. Bisection, cap and criterion as E20/E24.
Droop reference: E24 K = 0 (results/e24/cct_zero.jsonl): worst 286.6 ms (bus 38), median 663.3 ms, 13 capped.

Controller: when these runs were packed, results/e22/wn_kn24_q0.02_K.npy did not exist, so the runs use
results/e25/kn24_q0.02_K.npy. The interval-proved version (results/e22/wn_kn24_q0.02_K.npy / _P.npy, 119/119) has since
appeared; its K differs from the e25 K by at most 9.9e-4 per entry (solver noise), and results/e22/cct_wn_kn24_q0.02.json
cert_cct_s is identical on all 39 buses to the clearing times used here (computed by experiments/e24b/cert_exit.py with
the e22 cct_wa.py rule from the e25 P; the same code reproduces the e22 cert_cct_s of wr a0.2 and K60 exactly). So the
safety runs below are at the proved certified CCTs (42 to 340 ms), with K from the e25 file.

kn24 q0.02 (39 buses per latency; 16 capped at 1 s for every latency):

| latency | worst bus 38 | median | better / worse than droop (> 2 ms) | safe at exit time |
|---|---|---|---|---|
| droop (E24) | 286.6 | 663.3 | | |
| 0 ms (50 Hz hold) | 356.2 | 764.4 | 25 / 1 | 39/39 |
| 50 ms | 333.2 | 702.7 | 25 / 1 | 39/39 |
| 100 ms | 322.6 | 675.6 | 20 / 4 | 39/39 |
| 150 ms | 322.6 | 657.5 | 14 / 10 | 39/39 |

- Worst bus stays above droop at every latency (+69.6, +46.6, +36.0, +36.0 ms). The median falls below droop at 150 ms
  (657.5 vs 663.3).
- Bus 30 is worse than droop at every latency (868.2 to 815.7 ms vs droop capped at 1 s; -131.8 to -184.3 ms). At 150 ms
  the other 9 worse buses lose 2.7 to 8.8 ms (6, 10, 11, 13, 19, 23, 32, 33, 36).
- For comparison, K60 without PMU (E24, 120 Hz hold, no latency) had worst 408.5 ms; kn24 at 0 ms gives 356.2. These are
  different controllers and different hold rates, so this is not a latency effect.
- No non-monotone bisection in any of the 156 runs. Wide-area signal at the safety runs: max |K e| 1.22 to 4.36 pu.

wr a0.2 and K60 with latency: not run yet (see Status).

## Limits

- Task 1 shipped-data trapezoidal CCTs are still drifting at 1/1920 (by up to 23 ms between 1/960 and 1/1920 at bus 34);
  quote backward Euler at 1/480 or the corrected data instead.
- "ra = 0" and the xd2 fractions are my choices, not data from any source.
- kn24 runs use the e25 K (max entry difference 9.9e-4 from the proved e22 K). The safety result (39/39 at 150 ms) is an
  empirical check in one full-order model.
- The E20/E24 headline numbers are all at dt 1/120. The step-refinement check (droop and K60, dt 1/240 and 1/480) is
  done for 7 buses; the other 32 buses are only known at 1/120.
- Same actuator idealisation as E24 (5 ms lag TGOV1N, no turbine), GENROU rotor angles as the PMU signal (a real PMU
  measures bus voltage phasors), no packet loss or jitter, the 1 s cap gives lower bounds for 16 buses.
- E24 found that a 1/120 s hold already costs 2 to 4% of CCT in the classical check; the 50 Hz hold here is coarser.

## Files

experiments/e24b/: xd2_check.py, cosim.py (copy of e24), cosim_pmu.py, run_pmu.py, cert_exit.py, kaggle_pack.py,
summarize.py, run_dt.py. results/e24b/: xd2_runs.jsonl, xd2_runs_pass2.jsonl, xd2.json, dt_{zero,wa}_dt{240,480}.jsonl, cert_exit.json, pmu_kn24_tau{0,50,100,150}.jsonl, summary.json.
