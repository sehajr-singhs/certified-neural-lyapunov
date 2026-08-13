# 4-D Prop-2 violation, where it lives (E11, all 5 seeds)

Every number below is read from the committed results/e11_seed{0..4}.json or computed by evaluating the already-trained, committed checkpoint (results/lyap_pd4d_seed0.pt) at dense grid points; no verifier ran to produce this report.

## Five-seed summary

| seed | dense min Prop-2 F | frac violated | (4a) violated | beta_max | Track B hole |
|---|---|---|---|---|---|
| 0 | -0.05043 | 0.0046 | 0.0 | 0.0 | None |
| 1 | -0.05362 | 0.0039 | 0.0 | 0.0 | None |
| 2 | -0.04738 | 0.0026 | 0.0 | 0.0 | None |
| 3 | -0.05008 | 0.0028 | 0.0 | 0.0 | None |
| 4 | -0.05664 | 0.0055 | 0.0 | 0.0 | None |

All five seeds: (4a) is structural and clean (frac_4a_violated = 0.0, full box including x* certifies at zero tolerance). Prop-2 is genuinely violated on all five: no tested hole up to 20% of the box certifies, beta_max = 0.0 on every seed (versus >=4.0 at 2-D), and the supplementary method_recheck_4d (ran on seeds 1-4; seed 0's first attempt crashed before reaching it, core result unaffected) confirms neither plain CROWN nor CROWN-Optimized certifies within budget on any of those four.

## Seed-0 dense violation map, two panels

- Naive slice (gen 9 pinned at equilibrium): min F = 0.00032
- Worst-case projection (gen 9 free over its box): min F = -0.04761
- Projection's worst point: delta_5=0.4741 rad, omega_5=0.0174 Hz, at gen-9 delta_9=0.1289 rad, omega_9=0.0000 Hz -- i.e. the worst violation found here needs BOTH generators to move, not just gen 5.

Both panels are dense evaluation, not verification: a negative F found here is a genuine violation at a real, explicitly-evaluated state (an existence witness), not a claim about the whole shaded area, and a point NOT shaded is not thereby certified.

