# E18 data sources

## Network, loads, dispatch: MATPOWER case39

- File: `data/case39.m` from the MATPOWER repository, https://github.com/MATPOWER/matpower/blob/master/data/case39.m
- Downloaded 2026-12-26 from raw.githubusercontent.com, master branch (master head a3a6d8241ef5, last commit touching the
  file c58dd59a1b85, 2019-05-21). Copied verbatim to `experiments/e18/data/case39.m`, sha256
  `440833f998d1d8768c620477dacb6afd4e03f25f394bb0d200524513ad3fdc3c`.
- MATPOWER: R. D. Zimmerman, C. E. Murillo-Sanchez, R. J. Thomas, "MATPOWER: Steady-State Operations, Planning and Analysis
  Tools for Power Systems Research and Education," IEEE Trans. Power Systems 26(1), 12-19, 2011. BSD 3-clause license.
- The case file itself cites: G. W. Bills et al., "On-Line Stability Analysis Study," EEI RP90-1, 1970; M. A. Pai,
  Energy Function Analysis for Power System Stability, Kluwer, 1989; T. Athay, R. Podmore, S. Virmani, "A Practical Method
  for the Direct Analysis of Transient Stability," IEEE Trans. PAS-98(2), 573-584, 1979.

## Machine data: x'_d, H, D

- Values (100 MVA system base): x'_d = 0.0310, 0.0697, 0.0531, 0.0436, 0.1320, 0.0500, 0.0490, 0.0570, 0.0570, 0.0060;
  H = 42, 30.3, 35.3, 28.6, 26, 34.8, 26.4, 24.3, 34.5, 500 s; D = 50 for every machine. Order = MATPOWER gen order
  (buses 30..39).
- Taken from `test_system_10gen.m` (field `mpc.gen_dyn`) of the pg-sync-models MATLAB toolbox, T. Nishikawa,
  https://sourceforge.net/projects/pg-sync-models/ (pg_sync_models.zip, sha256
  `efdca7522192fc0a3819b289551ce8e128d2fbf4109c1da3395c02e865216dc8`, GPL v2). That file states the dynamic data are from
  M. A. Pai, Energy Function Analysis for Power System Stability, Kluwer, 1989 (which takes them from Athay et al. 1979).
  I did not check the numbers against the book itself; they are the toolbox transcription.
- The same toolbox is what the upstream repository (Wenqi-Cui/Lyapunov-Regularized-RL) credits for its Kron reduction, and
  its `EN_model.m` is the reduction recipe followed here: T. Nishikawa and A. E. Motter, "Comparative analysis of existing
  models for power-grid synchronization," New J. Phys. 17, 015012, 2015.
- H and D are not used to build K, gamma, A; they enter M only. They equal the H and D stored in
  `upstream/IEEE_39bus_Kron.mat` exactly (see `match.json`).

## Things used from this repository

- `upstream/IEEE_39bus_Kron.mat` (comparison target only).
- `upstream/Sol_lossy_std_0221.mat` droop gains and `src/data.py` MAX_ACTION saturation levels, through `src/data.py`,
  for the closed-loop simulations (same controller as experiments/e16).
