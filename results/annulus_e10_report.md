# Certified annulus around the operating point (E10, annulus reading)

Every number below is read directly from the committed E10 results (results/e10_seed{0..4}.json, results/e10_dreal.json); nothing was re-verified to produce this reading.

## Geometry

- Outer boundary (certified ring extends to): delta_5 in [0.1089, 0.7089] rad (6.24 to 40.62 deg), omega_5 in [-0.4000, 0.4000] Hz.
- Inner excluded neighbourhood (blue, not certified): +/- 0.015 rad (0.859 deg), +/- 0.02 Hz around the equilibrium.
- Shape: a SQUARE annulus (SliceSpec.punctured: outer box cut into a 3x3 grid, centre cell removed = 8 rectangular tiles), not a circular ring.
- Outer box stays entirely inside linear (unsaturated) droop: +/-0.4 Hz vs saturation at 0.453 Hz.

## Per-seed certification of the ring (Track B, Proposition 2)

| seed | eps | certified | tiles certified | failed tile | margin | audit min F |
|---|---|---|---|---|---|---|
| 0 | 0.0 | True | 8/8 | None | 0.0 | 0.0009385 |
| 1 | 0.0 | True | 8/8 | None | 0.0 | 0.0009867 |
| 2 | 0.0 | True | 8/8 | None | 0.0 | 0.0015243 |
| 3 | 0.0 | True | 8/8 | None | 0.0 | 0.001016 |
| 4 | 0.0 | True | 8/8 | None | 0.0 | 0.0007517 |

## (4a) over the FULL box, including the excluded neighbourhood

| seed | eps | certified | verdict |
|---|---|---|---|
| 0 | 0.0 | True | verified |
| 1 | 0.0 | True | verified |
| 2 | 0.0 | True | verified |
| 3 | 0.0 | True | verified |
| 4 | 0.0 | True | verified |

## Smaller holes tried and refused (why 0.05 is not arbitrary)

- seed 0: inner_frac values [0.01, 0.02] returned verdict 'unknown' (tile [0, 1]), budget-limited, not refuted.
- seed 1: inner_frac values [0.01, 0.02] returned verdict 'unknown' (tile [0, 1]), budget-limited, not refuted.
- seed 2: inner_frac values [0.01, 0.02] returned verdict 'unknown' (tile [1, 1]), budget-limited, not refuted.
- seed 3: inner_frac values [0.01, 0.02] returned verdict 'unknown' (tile [0, 1]), budget-limited, not refuted.
- seed 4: inner_frac values [0.01, 0.02] returned verdict 'unknown' (tile [0, 1]), budget-limited, not refuted.

## dReal SMT cross-check (WSL2, delta=1e-3), exact Track B tiles

| seed | (4a) full box | Prop 2, 8 tiles |
|---|---|---|
| 0 | certified (1/1) | certified (8/8) |
| 1 | certified (1/1) | certified (8/8) |
| 2 | certified (1/1) | certified (8/8) |

No dReal run on seeds 3, 4 (E10 ran dReal on seeds 0-2 only, per its own seed-representative convention).

## JacobianOP cross-check

Caveat: JacobianOP's 24-box soundness scan samples random sub-boxes across the FULL centered box (some overlapping the excluded neighbourhood), not the exact 8-tile Track B partition. It is a general soundness corroboration of CROWN on this V, not a tile-exact replication the way dReal is.

- seed 0: agreement=True, contradictions=0
- seed 1: agreement=True, contradictions=0
- seed 2: agreement=True, contradictions=0
- seed 3: agreement=True, contradictions=0
- seed 4: agreement=True, contradictions=0
