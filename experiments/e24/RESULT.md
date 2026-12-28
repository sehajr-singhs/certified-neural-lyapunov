# E24: does the E22 wide-area win survive full-order dynamics? (ANDES, case39)

Short answer: yes. In ANDES full order (GENROU + IEEEX1 + IEEEST, the E20 "droop" job) the wide-area controller
u = sat(c w + K e) (K = results/e22/wa_k60_d0.5_w4_K.npy) raises the worst-bus CCT from 286.6 ms to 408.5 ms
(bus 38 both times, +121.9 ms, +42.5%) and the median over 39 bus faults from 663.3 ms to 900.8 ms (+237.5 ms, +35.8%).
The classical model gave 334 -> 475 ms (+141 ms, +42.2%) and 716 -> 939 ms (+223 ms, +31.1%). So the absolute worst-bus
gain shrinks by about 19 ms while the relative gain is unchanged, and the median gain is slightly larger. Wide-area is
longer on 25 buses, shorter on none, and within the 2 ms bisection tolerance on 14 (13 capped at 1 s for both, plus
bus 3 at +1.6 ms, where droop is 998.4 ms and wide-area is capped). All 39 faults cleared at the wide-area certified
CCT are stable in ANDES.
All numbers: results/e24/summary.json (built by experiments/e24/summarize.py from the jsonl files below).

## Method

- System: exactly the E20 "droop" job (experiments/e20/run_cct.py JOBS["droop"]): MATPOWER case39 network, shipped
  GENROU/IEEEX1/IEEEST data, Sn = 1000 MVA, xd2 = xq2 = 0.75 x'_d, shipped governors removed, our saturating droop as
  TGOV1N DROOP_1..10 (T1 = 5 ms lag, valve limits pm0 +- umax), constant-impedance loads, E20 clearance fix.
- Wide-area term by co-simulation (experiments/e24/cosim.py): ANDES' own per-step perturbation hook (TDS.callpert) runs
  at the start of every integration step with the converged state at time t. It computes
  e = [(delta_i - delta_1) - (delta_i^eq - delta_1^eq), i = 2..10; 60 (omega_i - 1), i = 1..10]
  and writes paux0_i = -(K e)_i into DROOP_i. The value is held for the step (zero-order hold).
- Stability criterion, bisection, cap and tolerance: unchanged from E20 (sim.judge, [0, 1 s], 2 ms, fault at t = 1 s,
  run to 21 s, ANDES step 1/120 s). Droop bracket points = the E20 ones; wide-area bracket point = the certified CCT.
- Compute: Kaggle kernels cnl-e24-a (wide-area, plus the classical check) and cnl-e24-b (K = 0), 4 CPUs each.

## Conventions and units (checked, not assumed)

- Per unit: after ANDES setup, TGOV1N pref0 equals GENROU tm on the 100 MVA system base, gain = 1/R equals 60 c_i, and
  VMAX - pref0 equals umax_i (printed in the session, all 10 machines). paux0 is a service added to pref and is not
  rescaled, so it is on the 100 MVA base, the same base as K.
- Saturation: the valve command is pm0 - [c_i 60 (omega_i - 1) + (K e)_i]. TGOV1N's anti-windup lag clips the lagged
  total to pm0 +- umax_i. This is the same total limit |c w + K e| <= umax as cct_wa.py, but applied after the 5 ms lag
  instead of instantly.
- Angles: ANDES GENROU.delta (rad), the same array e20/sim.run stores. Machine k = GENROU_k at bus 29 + k, the same
  order as lure_q.py / src/data.py (an assert in cosim.make checks it). In the classical model delta is the angle of
  the EMF behind x'_d; in GENROU it is the rotor q-axis angle. Their equilibrium offsets cancel in e, but they differ
  during transients.
- Reference: the full-order pre-fault equilibrium from ANDES initialisation (angles at t = 0, omega = 1). In cct_wa.py
  the reference is lure_q (d0, om0), where om0 is a small common frequency offset of the lossy classical equilibrium.
  ANDES initialises pm0 to balance at omega = 1, so the speed reference here is exactly 0 Hz and the droop starts with
  full headroom. The E20 droop job already had this difference.
- Speed signal: rotor speed deviation in Hz, 60 (omega - 1), as in the classical w.

## Verification

1. K = 0 reproduces the E20 droop job: identical CCT (difference 0.0 ms) on all 23 buses E20 ran
   (summary.json k0_reproduces_e20). This is close to a tautology (paux0 stays 0), but it confirms the hook does not
   perturb the run.
2. Implementation check against the classical model: the E20 GENCLS replica of our classical model, same co-simulation,
   settle-only criterion (E20_ANGLIM = 1e9, the cct_wa.py criterion), buses 38, 29, 33, 31:

   | bus | ANDES classical replica, wide-area | e22 cct_wa.py |
   |---|---|---|
   | 38 | 457.3 ms | 475 ms |
   | 29 | 485.7 ms | 504 ms |
   | 33 | 517.9 ms | 526 ms |
   | 31 | 530.0 ms | 543 ms |

   The co-sim runs 1.5 to 3.7% short. At bus 38, updating every 1/600 s instead of 1/120 s (results/e24/classical_dt_check.jsonl)
   moves the CCT from 457.3 ms to the interval [465, 470) ms (465 stable, 470 unstable), so most of the gap is the
   120 Hz zero-order hold of a high-gain term (|K| entries up to 67.7 pu per rad or Hz). The rest is the 5 ms lag and
   the om0 reference; I did not separate those. Sign, units and ordering are therefore right, and the 120 Hz
   co-simulation is slightly pessimistic for the wide-area controller.

## Results: ANDES full-order CCT per bus fault (ms)

"1000" = still stable when cleared at the 1 s cap (a lower bound). Classical columns from results/e22/cct_wa_k0_d0.5_w4.json
and cct_wa_k60_d0.5_w4.json. Cert = wide-area certified CCT (cert_cct_s). Safe = ANDES stable when cleared at Cert.

| bus | classical droop | classical WA | ANDES droop | ANDES WA | WA - droop | WA cert | safe at cert |
|---|---|---|---|---|---|---|---|
| 1 | 1000 | 1000 | 1000 | 1000 | 0 | 879 | yes |
| 2 | 1000 | 1000 | 759.7 | 1000 | +240.3 | 218 | yes |
| 3 | 1000 | 1000 | 998.4 | 1000 | +1.6 | 227 | yes |
| 4 | 1000 | 1000 | 1000 | 1000 | 0 | 224 | yes |
| 5 | 578 | 699 | 574.6 | 708.2 | +133.6 | 179 | yes |
| 6 | 497 | 578 | 499.0 | 581.8 | +82.8 | 167 | yes |
| 7 | 1000 | 1000 | 1000 | 1000 | 0 | 268 | yes |
| 8 | 1000 | 1000 | 1000 | 1000 | 0 | 252 | yes |
| 9 | 1000 | 1000 | 1000 | 1000 | 0 | 1000 | yes |
| 10 | 553 | 651 | 512.9 | 603.3 | +90.4 | 194 | yes |
| 11 | 721 | 926 | 643.6 | 851.0 | +207.4 | 213 | yes |
| 12 | 1000 | 1000 | 1000 | 1000 | 0 | 1000 | yes |
| 13 | 739 | 971 | 663.3 | 900.8 | +237.5 | 230 | yes |
| 14 | 1000 | 1000 | 1000 | 1000 | 0 | 252 | yes |
| 15 | 1000 | 1000 | 1000 | 1000 | 0 | 303 | yes |
| 16 | 716 | 1000 | 481.2 | 623.9 | +142.7 | 148 | yes |
| 17 | 1000 | 1000 | 1000 | 1000 | 0 | 216 | yes |
| 18 | 1000 | 1000 | 1000 | 1000 | 0 | 290 | yes |
| 19 | 507 | 611 | 409.3 | 479.3 | +70.0 | 159 | yes |
| 20 | 586 | 782 | 488.1 | 656.2 | +168.1 | 228 | yes |
| 21 | 1000 | 1000 | 983.0 | 1000 | +17.0 | 245 | yes |
| 22 | 563 | 698 | 692.8 | 1000 | +307.2 | 191 | yes |
| 23 | 683 | 846 | 526.2 | 674.8 | +148.6 | 207 | yes |
| 24 | 1000 | 1000 | 1000 | 1000 | 0 | 223 | yes |
| 25 | 507 | 598 | 411.3 | 509.1 | +97.8 | 173 | yes |
| 26 | 444 | 643 | 415.7 | 571.6 | +155.9 | 208 | yes |
| 27 | 985 | 1000 | 897.2 | 1000 | +102.8 | 1000 | yes |
| 28 | 486 | 939 | 429.4 | 781.7 | +352.3 | 250 | yes |
| 29 | 351 | 504 | 312.2 | 437.5 | +125.3 | 177 | yes |
| 30 | 1000 | 1000 | 1000 | 1000 | 0 | 245 | yes |
| 31 | 447 | 543 | 480.5 | 609.4 | +128.9 | 187 | yes |
| 32 | 508 | 629 | 469.3 | 577.6 | +108.3 | 205 | yes |
| 33 | 462 | 526 | 382.8 | 438.0 | +55.2 | 166 | yes |
| 34 | 529 | 729 | 431.5 | 606.9 | +175.4 | 226 | yes |
| 35 | 528 | 665 | 872.8 | 1000 | +127.2 | 205 | yes |
| 36 | 578 | 726 | 479.0 | 612.5 | +133.5 | 216 | yes |
| 37 | 471 | 613 | 390.6 | 527.6 | +137.0 | 191 | yes |
| 38 | 334 | 475 | 286.6 | 408.5 | +121.9 | 168 | yes |
| 39 | 1000 | 1000 | 1000 | 1000 | 0 | 389 | yes |

Summary (39 faults; medians include capped values at 1000 ms):

| | classical droop | classical WA | ANDES droop | ANDES WA |
|---|---|---|---|---|
| worst (bus 38) | 334 | 475 | 286.6 | 408.5 |
| median | 716 | 939 | 663.3 | 900.8 |
| capped at 1 s | | | 13 | 19 |

- The 20 buses uncapped in ANDES for both controllers: median CCT 474.1 ms (droop) vs 605.1 ms (wide-area), gain
  min 55.2, median 133.6, max 352.3 ms.
- Full-order over classical CCT ratio (both uncapped): droop min 0.672, median 0.889, max 1.653 (n = 23); wide-area
  min 0.784, median 0.861, max 1.122 (n = 19). Full order costs the wide-area controller about as much as it costs droop.
- Safety: 39 / 39 stable when cleared at the wide-area certified CCT, none flagged spurious_clear. Where the ANDES
  wide-area CCT is below 1 s, it exceeds the certified CCT by a factor of 2.43 (bus 38) to 4.22, median 2.98 (n = 20).
- No bisection was non-monotone (0 of 39 for each controller).
- Size of the wide-area signal in the safety runs: max |K e| per run 4.97 to 21.8 pu (median 13.4) on 100 MVA. The total
  command saturated (any machine) on 11 to 244 of about 2530 steps (median 75).

## Limitations

- Sampling: K e is updated once per ANDES step (1/120 s) and held. No PMU latency or communication delay is modelled
  here (E22's cct_wa_delay.py covers delay in the classical model only). The classical check shows the 120 Hz hold
  alone costs about 8 to 13 ms of CCT at bus 38 (457.3 ms vs [465, 470) ms).
- Lag: the whole command (droop + wide-area) passes the TGOV1N 5 ms lag, and saturation acts on the lagged value
  (anti-windup), not instantly as in cct_wa.py.
- Actuator: as in E20, the droop/wide-area power is injected as a fast mechanical-power command through a governor
  model with only a 5 ms lag. No turbine, rate limit or valve dynamics. This is an idealised actuator (a fast
  storage/inverter-like device would be closer than a steam turbine).
- Angle convention: e uses GENROU rotor angles, while K was designed on classical EMF angles. The reference uses the
  full-order equilibrium (omega = 1), not lure_q's om0.
- The model variant is the E20 xd2 = 0.75 x'_d one (the shipped xd2 gives non-physical terminal-fault behaviour, see
  E20). Results for other machine data are not tested.
- The certificate is a classical-model certificate. The safety result (39 / 39) is an empirical check in one
  full-order model, not a proof for the full-order system.
- Capped buses (1 s) give lower bounds only; 13 buses are capped for both controllers and carry no comparison.

## Files

- experiments/e24/cosim.py, run_e24.py, kaggle_pack.py, summarize.py
- results/e24/cct_wa.jsonl (full-order wide-area, with safety run), cct_zero.jsonl (full-order K = 0),
  cct_wa_cls_settle.jsonl (classical replica check), classical_dt_check.jsonl (bus 38 at 120 vs 600 Hz), summary.json
