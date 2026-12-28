# paper_ne39 changes (Dec 27, 2026 rewrite, draft v2)

Rewrite of the working paper into the full research paper. Build:

    python make_numbers.py      # numbers.tex, numbers_sources.txt, *_table.tex, smallsig_merged.json (reads results/ only)
    python make_figs.py         # fig_*.pdf / fig_*.png (reads results/ and smallsig_merged.json)
    pdflatex main && bibtex main && pdflatex main && pdflatex main

No file under experiments/ or results/ was edited. Every number in main.tex is a `\N...` macro from make_numbers.py,
except constants of the method or of the test setup (beta = 1 and 0.1, inertia ranges [0.7, 1.3] and [0.85, 1.15], the 1 s
fault cap, 1 ms RK4 step, 20 s horizon, 2 ms ANDES bisection tolerance, the 1/120 s ANDES step, the 5 ms governor lag,
x''_d = 0.75 x'_d and 0.6 x'_d, dyadic 1/1024 s clearing grid, 40,001-point sector grid, 30-digit interval arithmetic,
box-adaptation factors 1.02 and 1.3, 400,000 sampled states, 1e-3 convergence tolerance, the tested latencies 50/100/150/250 ms,
the alpha range 0.1 to 1, the norm-bound design constants k = 24 and q = 0.02, the 3 to 6 cycle protection band, generator
and bus labels used as identifiers).

## Sections

| section | content | main sources |
|---|---|---|
| Abstract | problem, three methods, headline numbers, negatives | all below |
| 1 Introduction | problem, related work, contributions, what is not claimed | refs.bib |
| 2 Model | swing model, coordinates, rebuild and match, saturating droop, bus faults with the |E|^2 G_kk fix, line trips, inertia, load steps | results/e18/match.json, contingencies.json, cct_lines.json; results/e16/lure_q.json, nnctrl_analysis.json; src/data.py (MAX_ACTION) |
| 3.1 Method A | sector form, Q-form LMI, adaptive boxes, interval proof, Theorem 1, region CCT, inertia, N-1 and load steps | results/e16/lure_q.json |
| 3.2 Method B | validated integration (Lohner, Taylor order 10, droop-kink handling), integrator validation | results/e19/validation.json, equilibrium_residual.json |
| 3.3 Method C | Y = KQ wide-area synthesis, neural residual cone, gain-norm bound, exact lifted small-signal latency test | experiments/e22/wide_area.py, experiments/e25/delay_smallsig.py (read only) |
| 4.1 Proved region | coverage, extents, sample check (Fig. 2, Table 1) | results/e13, e15, e16 check*/adapt*/popov/fam |
| 4.2 Bus faults, line trips, inertia | Fig. 3, Tables S1 to S3 | results/e16/cct_bus.json, cct_lines_b*.json, robustM_*.json, cct_bus_k*.json |
| 4.3 Validated integration | Fig. 4 | results/e19/cct19.json, sim_check.json, cover_partial.json |
| 4.4 Controllers | learned decentralized (negative), wide-area (Table 2, Fig. 5), neural residual | results/e16/nnctrl_analysis.json, signaware_b0.01.json; results/e21/*.json; results/e22/wa_*, cct_wa_*, wr_*, cct_wr_*, *gamma*, *residual* |
| 4.5 ANDES full order | subtransient data, droop safety, wide-area (Fig. 6) | results/e20/summary.json, andes_models.json, terminal_fault_check.json; results/e24/summary.json, classical_dt_check.jsonl |
| 4.6 Latency | full gain fails, scaled gains, norm-bounded synthesis, pending block (Fig. 7, Tables S4, S5) | results/e22/cctdelay_*.json; results/e25/delay_smallsig_hz50.json (current and as committed in ba7c498), kn*_P.npy, delay_margin_*.json |
| 4.7 Load step | droop only | results/e16/load_step_droop_b0.1_*.json |
| 5 Negative results and corrections | Table 3 | results/e16/popov_summary.json, fam_eval.json; results/e17/e17_kaggle_summary.json; results/e25/delay_margin_wa_k20_d0.5_w4.json; results/e20 |
| 6 Discussion and limitations | | |
| 7 Code and data availability | | |
| Supplement S1 to S3 | sector bounds, simulation settings, per-bus table S1, N-1 table S2, inertia table S3, norm-bounded tables S4 and S5 | as above |

Figures (make_figs.py, grayscale, TeX Gyre Heros, TrueType embedding): fig_pipeline (block diagram, no data),
fig_region, fig_cct, fig_e19, fig_classical, fig_andes, fig_delay. The old colored fig_cct and fig_extent are replaced;
fig_extent is folded into fig_region.

## Things to know

- results/e25/delay_smallsig_hz50.json was overwritten by the E25c run and now holds only the kn* designs. The small-signal
  margins of K60, K20, K60' and the scaled gains are read from the same file as committed in ba7c498 (`git show`), merged
  into smallsig_merged.json; any entry in the current file wins. Re-running delay_smallsig.py on all K files would remove
  this dependence.
- log det P^-1 of the kn* designs is computed from results/e25/kn*_P.npy (no JSON holds it).
- The status note's "damping ratio 0.087 vs 0.43" for the symmetric learned policy is not in any result file, so the paper
  uses the rollout costs and slopes in results/e21/*.json instead.
- The status note says the neural residual lengthens CCT "by 1 to 3 ms"; the result files give 1 to 4 ms (2 buses at 4 ms),
  and the paper uses the files.
- The kn* designs being on the K60' boxes (pair box 0.7) is taken from the status note and the E25c commit message; the
  kn*_K.npy files do not record it.
- Pending (render as bold "pending", \NhaveWN = 0): results/e22/wn_kn*_q*.json, cct_wn_kn*.json,
  cctdelay_wn_kn*_tau{0,100,150,250}.json. Rebuild after they land; Table S5, Fig. 7a and the Section 4.6 paragraph switch
  over automatically.

## Macro sources (generated from numbers_sources.txt)

| macro | value | source | used in main.tex |
|---|---|---|---|
| `\NpfMismatch` | \ensuremath{2.2\times10^{-13}} | results/e18/match.json | yes |
| `\NpfIters` | 5 | results/e18/match.json | yes |
| `\NmatchRel` | \ensuremath{1.4\times10^{-13}} | results/e18/match.json | yes |
| `\NprefaultRes` | \ensuremath{2.5\times10^{-14}} | results/e18/match.json | no |
| `\NnBranches` | 46 | results/e18/contingencies.json | yes |
| `\NnTrippable` | 35 | results/e18/contingencies.json | yes |
| `\NnIslanding` | 11 | results/e18/contingencies.json | yes |
| `\NnLineEnd` | 70 | results/e18/cct_lines.json | yes |
| `\NnLineEndCapped` | 28 | results/e18/cct_lines.json | yes |
| `\NlineTopMin` | 295 | results/e18/cct_lines.json | yes |
| `\NlineTopMax` | 495 | results/e18/cct_lines.json | yes |
| `\NsatOne` | 0.0144 | results/e16/nnctrl_analysis.json (droop_gain) and src/data.py (MAX_ACTION) | yes |
| `\NsatTen` | 0.034 | results/e16/nnctrl_analysis.json (droop_gain) and src/data.py (MAX_ACTION) | yes |
| `\NsatMin` | 0.40 | results/e16/nnctrl_analysis.json (droop_gain) and src/data.py (MAX_ACTION) | yes |
| `\NsatMax` | 0.64 | results/e16/nnctrl_analysis.json (droop_gain) and src/data.py (MAX_ACTION) | yes |
| `\Neqres` | \ensuremath{2.2\times10^{-16}} | results/e16/lure_q.json | yes |
| `\Npivots` | 119 | results/e16/lure_q.json | yes |
| `\NrhoE` | \ensuremath{2.02\times10^{-6}} | results/e13/quad_cert_full.json | yes |
| `\NcovE` | 0.11 | results/e15/true_roa_full.json | yes |
| `\NnDirs` | 500 | results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json | yes |
| `\NcovU` | 3.7 | results/e16/check.json | yes |
| `\NcovMinU` | 2.6 | results/e16/check.json | no |
| `\NcovMaxU` | 13.3 | results/e16/check.json | no |
| `\NgainU` | 37 | results/e16/check.json | no |
| `\NchkU` | -1.38 | results/e16/check.json | no |
| `\NcovA` | 10.2 | results/e16/check_adapt_P_b1_d0.5_w0.1_aw.json | yes |
| `\NcovMinA` | 5.5 | results/e16/check_adapt_P_b1_d0.5_w0.1_aw.json | no |
| `\NcovMaxA` | 22.4 | results/e16/check_adapt_P_b1_d0.5_w0.1_aw.json | no |
| `\NgainA` | 95 | results/e16/check_adapt_P_b1_d0.5_w0.1_aw.json | yes |
| `\NchkA` | -1.59 | results/e16/check_adapt_P_b1_d0.5_w0.1_aw.json | yes |
| `\NcovB` | 17.3 | results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json | yes |
| `\NcovMinB` | 9.2 | results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json | yes |
| `\NcovMaxB` | 31.1 | results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json | yes |
| `\NgainB` | 159 | results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json | yes |
| `\NchkB` | -1.96 | results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json | yes |
| `\NcovLPB` | 17.3 | results/e16/popov_summary.json | yes |
| `\NcovLPA` | 10.3 | results/e16/popov_summary.json | no |
| `\NetaNonzeroB` | 16 | results/e16/popov_summary.json | yes |
| `\NetaNonzeroA` | 93 | results/e16/popov_summary.json | no |
| `\NfamN` | 16 | results/e16/fam_eval.json | yes |
| `\NfamUnion` | 17.4 | results/e16/fam_eval.json | yes |
| `\NfamSingle` | 17.1 | results/e16/fam_eval.json | yes |
| `\NangMinA` | 0.29 | results/e16/adapt_b1_d0.5_w0.1_aw.json | no |
| `\NangMaxA` | 0.55 | results/e16/adapt_b1_d0.5_w0.1_aw.json | no |
| `\NfrMinA` | 0.10 | results/e16/adapt_b1_d0.5_w0.1_aw.json | no |
| `\NfrMaxA` | 0.78 | results/e16/adapt_b1_d0.5_w0.1_aw.json | no |
| `\NfrOneA` | 0.33 | results/e16/adapt_b1_d0.5_w0.1_aw.json | yes |
| `\NangMinB` | 0.58 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json | yes |
| `\NangMaxB` | 0.97 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json | yes |
| `\NfrMinB` | 0.21 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json | yes |
| `\NfrMaxB` | 1.00 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json | yes |
| `\NfrOneB` | 0.64 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json | no |
| `\NnState` | 19 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json, results/e16/lure_q.json | yes |
| `\NnMach` | 10 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json, results/e16/lure_q.json | yes |
| `\NnChan` | 100 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json, results/e16/lure_q.json | yes |
| `\NnCoupling` | 90 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json, results/e16/lure_q.json | yes |
| `\Nsatx` | 23 | results/e16/adapt_b1_d0.5_w0.1_aw.json with the saturation frequency above | yes |
| `\NsatxB` | 44 | results/e16/adapt_b0.1_d0.7_w0.6_aw.json with the saturation frequency above | no |
| `\Nnbus` | 39 | results/e16/cct_bus.json | yes |
| `\NnbusCapped` | 16 | results/e16/cct_bus.json | yes |
| `\NnbusUnc` | 23 | results/e16/cct_bus.json | yes |
| `\NbusSimMin` | 334 | results/e16/cct_bus.json | yes |
| `\NbusSimMax` | 985 | results/e16/cct_bus.json | yes |
| `\NbusSimMed` | 716 | results/e16/cct_bus.json | no |
| `\NbusMinA` | 50 | results/e16/cct_bus.json | yes |
| `\NbusMaxA` | 258 | results/e16/cct_bus.json | no |
| `\NbusRatioA` | 15 | results/e16/cct_bus.json | no |
| `\NbusMinB` | 93 | results/e16/cct_bus.json | yes |
| `\NbusMaxB` | 667 | results/e16/cct_bus.json | yes |
| `\NbusRatioB` | 27 | results/e16/cct_bus.json | yes |
| `\NbusMinLP` | 92 | results/e16/cct_bus.json | yes |
| `\NbusMaxLP` | 664 | results/e16/cct_bus.json | no |
| `\NbusRatioLP` | 29 | results/e16/cct_bus.json | no |
| `\NbusMinU` | 29 | results/e16/cct_bus.json | no |
| `\NbusMaxU` | 107 | results/e16/cct_bus.json | no |
| `\NbusRatioU` | 9 | results/e16/cct_bus.json | no |
| `\NbusTaylorMax` | 1 | results/e16/cct_bus.json | yes |
| `\NbusCyclesB` | 5.6 | results/e16/cct_bus.json | yes |
| `\NfaultHorizon` | 1000 | results/e16/cct_bus.json | no |
| `\NnLines` | 10 | results/e16/cct_lines_b*.json | yes |
| `\NnLinesB` | 10 | results/e16/cct_lines_b*.json | yes |
| `\NnLinesA` | 8 | results/e16/cct_lines_b*.json | yes |
| `\NlineMinB` | 118 | results/e16/cct_lines_b*.json | yes |
| `\NlineMaxB` | 168 | results/e16/cct_lines_b*.json | yes |
| `\NlineRatioB` | 31 | results/e16/cct_lines_b*.json | yes |
| `\NlineMinA` | 64 | results/e16/cct_lines_b*.json | no |
| `\NlineRatioA` | 19 | results/e16/cct_lines_b*.json | no |
| `\NlinePivots` | 119 | results/e16/cct_lines_b*.json | yes |
| `\NrobAngMinW` | 0.24 | results/e16/robustM_b0.1_k0.7-1.3.json | yes |
| `\NrobAngMaxW` | 0.49 | results/e16/robustM_b0.1_k0.7-1.3.json | yes |
| `\NrobFrMinW` | 0.09 | results/e16/robustM_b0.1_k0.7-1.3.json | yes |
| `\NrobFrMaxW` | 0.67 | results/e16/robustM_b0.1_k0.7-1.3.json | yes |
| `\NrobChkW` | -1.74 | results/e16/robustM_b0.1_k0.7-1.3.json | yes |
| `\NrobAngMinN` | 0.39 | results/e16/robustM_b0.1_k0.85-1.15.json | yes |
| `\NrobAngMaxN` | 0.66 | results/e16/robustM_b0.1_k0.85-1.15.json | yes |
| `\NrobFrMinN` | 0.15 | results/e16/robustM_b0.1_k0.85-1.15.json | no |
| `\NrobFrMaxN` | 0.85 | results/e16/robustM_b0.1_k0.85-1.15.json | no |
| `\NrobChkN` | -2.09 | results/e16/robustM_b0.1_k0.85-1.15.json | yes |
| `\NkapMinW` | 32 | results/e16/cct_bus_k*.json | yes |
| `\NnKappa` | 5 | results/e16/cct_bus_k*.json | yes |
| `\NvNunc` | 23 | results/e19/cct19.json | yes |
| `\NvRatioMin` | 0.9994 | results/e19/cct19.json | yes |
| `\NvRatioMax` | 1.0016 | results/e19/cct19.json | yes |
| `\NvRatioMed` | 1.0002 | results/e19/cct19.json | yes |
| `\NvRegionMed` | 27 | results/e19/cct19.json | yes |
| `\NvCappedProved` | 16 | results/e19/cct19.json | yes |
| `\NvMinProved` | 334 | results/e19/cct19.json | no |
| `\NvBusEightProved` | 342 | results/e19/cct19.json | yes |
| `\NvBusEightFirst` | 343 | results/e19/cct19.json | yes |
| `\NvBusEightSim` | 334 | results/e19/cct19.json | yes |
| `\NvOrder` | 10 | experiments/e19/cct19.py P_ORDER default (method constant) | yes |
| `\NvSimCheckN` | 39 | results/e19/sim_check.json | yes |
| `\NvSimCheckOK` | 39 | results/e19/sim_check.json | yes |
| `\NvLibmN` | 200,000 | results/e19/validation.json | yes |
| `\NvLibmErr` | \ensuremath{9.1\times10^{-17}} | results/e19/validation.json | yes |
| `\NvLibmBound` | \ensuremath{8.9\times10^{-16}} | results/e19/validation.json | yes |
| `\NvNeTest` | 4 | results/e19/validation.json | yes |
| `\NvNeOK` | 4 | results/e19/validation.json | yes |
| `\NvEqRes` | \ensuremath{1.0\times10^{-13}} | results/e19/equilibrium_residual.json | yes |
| `\NvCoverN` | 28 | results/e19/cover_partial.json | yes |
| `\NvCoverMed` | 71 | results/e19/cover_partial.json | yes |
| `\NnnZero` | 7 | results/e16/nnctrl_analysis.json | yes |
| `\NnnEig` | \ensuremath{2.2\times10^{-6}} | results/e16/nnctrl_analysis.json | yes |
| `\NsignStatus` | infeasible | results/e16/signaware_b0.01.json | yes |
| `\NsignBeta` | 0.01 | results/e16/signaware_b0.01.json | yes |
| `\NcaCost` | 0.871 | results/e21/rnn_certaware_seed0.json, rnn_certaware_sym_seed0.json | yes |
| `\NcaSymCost` | 1.018 | results/e21/rnn_certaware_seed0.json, rnn_certaware_sym_seed0.json | yes |
| `\NcaDroopCost` | 0.723 | results/e21/rnn_certaware_seed0.json, rnn_certaware_sym_seed0.json | yes |
| `\NcaSymSlopeMax` | 5.0 | results/e21/rnn_certaware_seed0.json, rnn_certaware_sym_seed0.json | yes |
| `\NcaSymSlopeMin` | 1.2 | results/e21/rnn_certaware_seed0.json, rnn_certaware_sym_seed0.json | yes |
| `\NdroopGainMin` | 6.6 | results/e16/nnctrl_analysis.json | yes |
| `\NdroopGainMax` | 80.7 | results/e16/nnctrl_analysis.json | yes |
| `\NdrLogdet` | -66.6 | results/e22/wa_k0_d0.5_w4.json, cct_wa_k0_d0.5_w4.json | yes |
| `\NdrPivots` | 119 | results/e22/wa_k0_d0.5_w4.json, cct_wa_k0_d0.5_w4.json | no |
| `\NdrSimMin` | 334 | results/e22/wa_k0_d0.5_w4.json, cct_wa_k0_d0.5_w4.json | yes |
| `\NdrSimMed` | 716 | results/e22/wa_k0_d0.5_w4.json, cct_wa_k0_d0.5_w4.json | yes |
| `\NdrCertMin` | 11 | results/e22/wa_k0_d0.5_w4.json, cct_wa_k0_d0.5_w4.json | yes |
| `\NdrCapped` | 16 | results/e22/wa_k0_d0.5_w4.json, cct_wa_k0_d0.5_w4.json | no |
| `\NdrKnorm` | 0.0 | results/e22/wa_k0_d0.5_w4_K.npy | no |
| `\NwaLogdet` | -25.8 | results/e22/wa_k60_d0.5_w4.json, cct_wa_k60_d0.5_w4.json | yes |
| `\NwaPivots` | 119 | results/e22/wa_k60_d0.5_w4.json, cct_wa_k60_d0.5_w4.json | yes |
| `\NwaSimMin` | 475 | results/e22/wa_k60_d0.5_w4.json, cct_wa_k60_d0.5_w4.json | yes |
| `\NwaSimMed` | 939 | results/e22/wa_k60_d0.5_w4.json, cct_wa_k60_d0.5_w4.json | yes |
| `\NwaCertMin` | 148 | results/e22/wa_k60_d0.5_w4.json, cct_wa_k60_d0.5_w4.json | yes |
| `\NwaCapped` | 18 | results/e22/wa_k60_d0.5_w4.json, cct_wa_k60_d0.5_w4.json | no |
| `\NwaKnorm` | 69.0 | results/e22/wa_k60_d0.5_w4_K.npy | yes |
| `\NwaTLogdet` | -28.2 | results/e22/wa_k20_d0.5_w4.json, cct_wa_k20_d0.5_w4.json | yes |
| `\NwaTPivots` | 119 | results/e22/wa_k20_d0.5_w4.json, cct_wa_k20_d0.5_w4.json | no |
| `\NwaTSimMin` | 454 | results/e22/wa_k20_d0.5_w4.json, cct_wa_k20_d0.5_w4.json | yes |
| `\NwaTSimMed` | 894 | results/e22/wa_k20_d0.5_w4.json, cct_wa_k20_d0.5_w4.json | yes |
| `\NwaTCertMin` | 134 | results/e22/wa_k20_d0.5_w4.json, cct_wa_k20_d0.5_w4.json | yes |
| `\NwaTCapped` | 18 | results/e22/wa_k20_d0.5_w4.json, cct_wa_k20_d0.5_w4.json | no |
| `\NwaTKnorm` | 62.6 | results/e22/wa_k20_d0.5_w4_K.npy | yes |
| `\NwaWLogdet` | -17.4 | results/e22/wa_k60_d0.7_w4.json, cct_wa_k60_d0.7_w4.json | yes |
| `\NwaWPivots` | 119 | results/e22/wa_k60_d0.7_w4.json, cct_wa_k60_d0.7_w4.json | no |
| `\NwaWSimMin` | 451 | results/e22/wa_k60_d0.7_w4.json, cct_wa_k60_d0.7_w4.json | yes |
| `\NwaWSimMed` | 890 | results/e22/wa_k60_d0.7_w4.json, cct_wa_k60_d0.7_w4.json | yes |
| `\NwaWCertMin` | 175 | results/e22/wa_k60_d0.7_w4.json, cct_wa_k60_d0.7_w4.json | yes |
| `\NwaWCapped` | 18 | results/e22/wa_k60_d0.7_w4.json, cct_wa_k60_d0.7_w4.json | no |
| `\NwaWKnorm` | 69.3 | results/e22/wa_k60_d0.7_w4_K.npy | yes |
| `\NwrTwoLogdet` | -59.4 | results/e22/wr_k60d07_a0.2.json, cct_wr_k60d07_a0.2.json | yes |
| `\NwrTwoPivots` | 119 | results/e22/wr_k60d07_a0.2.json, cct_wr_k60d07_a0.2.json | yes |
| `\NwrTwoSimMin` | 405 | results/e22/wr_k60d07_a0.2.json, cct_wr_k60d07_a0.2.json | yes |
| `\NwrTwoSimMed` | 788 | results/e22/wr_k60d07_a0.2.json, cct_wr_k60d07_a0.2.json | yes |
| `\NwrTwoCertMin` | 15 | results/e22/wr_k60d07_a0.2.json, cct_wr_k60d07_a0.2.json | yes |
| `\NwrTwoCapped` | 17 | results/e22/wr_k60d07_a0.2.json, cct_wr_k60d07_a0.2.json | no |
| `\NwrTwoKnorm` | 13.9 | results/e22/wr_k60d07_a0.2_K.npy | yes |
| `\NwrThreeLogdet` | -53.4 | results/e22/wr_k60d07_a0.3.json, cct_wr_k60d07_a0.3.json | no |
| `\NwrThreePivots` | 119 | results/e22/wr_k60d07_a0.3.json, cct_wr_k60d07_a0.3.json | no |
| `\NwrThreeSimMin` | 414 | results/e22/wr_k60d07_a0.3.json, cct_wr_k60d07_a0.3.json | no |
| `\NwrThreeSimMed` | 805 | results/e22/wr_k60d07_a0.3.json, cct_wr_k60d07_a0.3.json | no |
| `\NwrThreeCertMin` | 19 | results/e22/wr_k60d07_a0.3.json, cct_wr_k60d07_a0.3.json | no |
| `\NwrThreeCapped` | 17 | results/e22/wr_k60d07_a0.3.json, cct_wr_k60d07_a0.3.json | no |
| `\NwrThreeKnorm` | 20.8 | results/e22/wr_k60d07_a0.3_K.npy | no |
| `\NwrFiveLogdet` | -42.6 | results/e22/wr_k60d07_a0.5.json, cct_wr_k60d07_a0.5.json | yes |
| `\NwrFivePivots` | 119 | results/e22/wr_k60d07_a0.5.json, cct_wr_k60d07_a0.5.json | no |
| `\NwrFiveSimMin` | 428 | results/e22/wr_k60d07_a0.5.json, cct_wr_k60d07_a0.5.json | yes |
| `\NwrFiveSimMed` | 832 | results/e22/wr_k60d07_a0.5.json, cct_wr_k60d07_a0.5.json | yes |
| `\NwrFiveCertMin` | 29 | results/e22/wr_k60d07_a0.5.json, cct_wr_k60d07_a0.5.json | yes |
| `\NwrFiveCapped` | 17 | results/e22/wr_k60d07_a0.5.json, cct_wr_k60d07_a0.5.json | no |
| `\NwrFiveKnorm` | 34.6 | results/e22/wr_k60d07_a0.5_K.npy | yes |
| `\NwaKmax` | 60 | results/e22/wa_k60_d0.5_w4.json | yes |
| `\NwaTKmax` | 20 | results/e22/wa_k20_d0.5_w4.json | no |
| `\NwaDpair` | 0.5 | results/e22/wa_k60_d0.5_w4.json | yes |
| `\NwaWDpair` | 0.7 | results/e22/wa_k60_d0.7_w4.json | yes |
| `\NwaWv` | 4 | results/e22/wa_k60_d0.5_w4.json | no |
| `\NwaKentry` | 67.7 | results/e22/wa_k60_d0.5_w4_K.npy | no |
| `\NwaSolveS` | 17 | results/e22/wa_k60_d0.5_w4.json | yes |
| `\NwaGainWorst` | 42 | results/e22/cct_wa_k60_d0.5_w4.json, cct_wa_k0_d0.5_w4.json | yes |
| `\NwaGainMed` | 31 | results/e22/cct_wa_k60_d0.5_w4.json, cct_wa_k0_d0.5_w4.json | no |
| `\NwaCertX` | 13 | results/e22/cct_wa_k60_d0.5_w4.json, cct_wa_k0_d0.5_w4.json | yes |
| `\NwaVolX` | 2.9 | results/e22/wa_k60_d0.5_w4.json, wa_k0_d0.5_w4.json | yes |
| `\NwaBetter` | 23 | results/e22/cct_wa_k60_d0.5_w4.json vs cct_wa_k0_d0.5_w4.json | yes |
| `\NwaWorse` | 0 | results/e22/cct_wa_k60_d0.5_w4.json vs cct_wa_k0_d0.5_w4.json | yes |
| `\NwaGainLo` | 15 | results/e22/cct_wa_k60_d0.5_w4.json vs cct_wa_k0_d0.5_w4.json | yes |
| `\NwaGainHi` | 453 | results/e22/cct_wa_k60_d0.5_w4.json vs cct_wa_k0_d0.5_w4.json | yes |
| `\NwaWorseBuses` | none | results/e22/cct_wa_k60_d0.5_w4.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NdrCertAdaptMin` | 93 | results/e16/cct_bus.json | yes |
| `\NwaCertBeatUni` | 39 | results/e22/cct_wa_k60_d0.5_w4.json vs cct_wa_k0_d0.5_w4.json and results/e16/cct_bus.json | yes |
| `\NwaCertBeatAdapt` | 38 | results/e22/cct_wa_k60_d0.5_w4.json vs cct_wa_k0_d0.5_w4.json and results/e16/cct_bus.json | yes |
| `\NwaCertLoseAdapt` | 30 | results/e22/cct_wa_k60_d0.5_w4.json vs cct_wa_k0_d0.5_w4.json and results/e16/cct_bus.json | yes |
| `\NgammaProved` | 0.805 | results/e22/wa_k20_d0.5_w4_gamma.json | yes |
| `\NgammaLogdet` | -35.3 | results/e22/wa_k20_d0.5_w4_gamma.json | no |
| `\NgammaPivots` | 129 | results/e22/wa_k20_d0.5_w4_gamma.json | yes |
| `\NgammaSteps` | 7 | results/e22/wa_k20_d0.5_w4_gamma.json | yes |
| `\NresGamma` | 0.5 | results/e22/wa_k20_d0.5_w4_residual_g0.5.json | yes |
| `\NresHidden` | 64 | results/e22/wa_k20_d0.5_w4_residual_g0.5.json | yes |
| `\NresEpochs` | 80 | results/e22/wa_k20_d0.5_w4_residual_g0.5.json | yes |
| `\NresLayers` | 3 | results/e22/wa_k20_d0.5_w4_residual_g0.5.json | yes |
| `\NresLonger` | 20 | results/e22/cct_wa_k20_resid_g0.5.json vs cct_wa_k20_d0.5_w4.json | yes |
| `\NresShorter` | 0 | results/e22/cct_wa_k20_resid_g0.5.json vs cct_wa_k20_d0.5_w4.json | no |
| `\NresLo` | 1 | results/e22/cct_wa_k20_resid_g0.5.json vs cct_wa_k20_d0.5_w4.json | yes |
| `\NresHi` | 4 | results/e22/cct_wa_k20_resid_g0.5.json vs cct_wa_k20_d0.5_w4.json | yes |
| `\NresSimMin` | 455 | results/e22/cct_wa_k20_resid_g0.5.json | no |
| `\NanDrMin` | 286.6 | results/e24/summary.json | yes |
| `\NanDrMed` | 663.3 | results/e24/summary.json | yes |
| `\NanWaMin` | 408.5 | results/e24/summary.json | yes |
| `\NanWaMed` | 900.8 | results/e24/summary.json | yes |
| `\NanWorstBus` | 38 | results/e24/summary.json | yes |
| `\NanGainWorst` | 42.5 | results/e24/summary.json | yes |
| `\NanGainMed` | 35.8 | results/e24/summary.json | no |
| `\NclGainWorst` | 42.2 | results/e24/summary.json | yes |
| `\NanBetter` | 25 | results/e24/summary.json | yes |
| `\NanWorse` | 0 | results/e24/summary.json | yes |
| `\NanTol` | 14 | results/e24/summary.json | yes |
| `\NanSafe` | 39 | results/e24/summary.json | yes |
| `\NanSafeN` | 39 | results/e24/summary.json | yes |
| `\NanOverCertMin` | 2.43 | results/e24/summary.json | yes |
| `\NanOverCertMax` | 4.22 | results/e24/summary.json | yes |
| `\NanOverCertMed` | 2.98 | results/e24/summary.json | yes |
| `\NanCapDr` | 13 | results/e24/summary.json | no |
| `\NanCapWa` | 19 | results/e24/summary.json | no |
| `\NanRatioWaMed` | 0.86 | results/e24/summary.json | yes |
| `\NanRatioDrMed` | 0.89 | results/e24/summary.json | yes |
| `\NanKeMax` | 21.8 | results/e24/summary.json | no |
| `\NanKzeroN` | 23 | results/e24/summary.json | yes |
| `\NanKzeroDiff` | 0.0 | results/e24/summary.json | yes |
| `\NanRepN` | 4 | results/e24/summary.json | yes |
| `\NanRepLo` | 1.5 | results/e24/summary.json | yes |
| `\NanRepHi` | 3.7 | results/e24/summary.json | yes |
| `\NanFastStable` | 465 | results/e24/classical_dt_check.jsonl | yes |
| `\NanFastUnstable` | 470 | results/e24/classical_dt_check.jsonl | yes |
| `\NanRepEight` | 457.3 | results/e24/summary.json | yes |
| `\NfxN` | 39 | results/e20/summary.json | yes |
| `\NfxSafeB` | 39 | results/e20/summary.json | yes |
| `\NfxSafeA` | 39 | results/e20/summary.json | no |
| `\NfxSim` | 1 | results/e20/summary.json | yes |
| `\NfxRatioMin` | 0.25 | results/e20/summary.json | yes |
| `\NfxRatioMax` | 0.77 | results/e20/summary.json | yes |
| `\NfxRatioMed` | 0.40 | results/e20/summary.json | yes |
| `\NfsSafeB` | 35 | results/e20/summary.json | yes |
| `\NfsSafeA` | 36 | results/e20/summary.json | no |
| `\NfsFailB` | 30, 33, 34, 38 | results/e20/summary.json | yes |
| `\NfsFailA` | 33, 34, 38 | results/e20/summary.json | no |
| `\NfsSpurB` | 38 | results/e20/summary.json | yes |
| `\NfsSpurA` | 33, 38 | results/e20/summary.json | no |
| `\NfsSim` | 2 | results/e20/summary.json | yes |
| `\NfsixN` | 23 | results/e20/summary.json | yes |
| `\NfsixSafe` | 23 | results/e20/summary.json | yes |
| `\NfdrN` | 23 | results/e20/summary.json | yes |
| `\NfdrSafe` | 23 | results/e20/summary.json | yes |
| `\NfdrSim` | 4 | results/e20/summary.json | no |
| `\NfdrRatioMin` | 0.67 | results/e20/summary.json | no |
| `\NfdrRatioMax` | 1.65 | results/e20/summary.json | no |
| `\NfdrOverMin` | 2.2 | results/e20/summary.json | yes |
| `\NfdrOverMax` | 5.9 | results/e20/summary.json | yes |
| `\NfclN` | 6 | results/e20/summary.json | no |
| `\NfclWithin` | 5 | results/e20/summary.json | no |
| `\NxdLow` | 9 | results/e20/andes_models.json | yes |
| `\NnGen` | 10 | results/e20/andes_models.json | yes |
| `\NtfShipDec` | 4 | results/e20/terminal_fault_check.json | yes |
| `\NtfFixDec` | 0 | results/e20/terminal_fault_check.json | no |
| `\NtfN` | 4 | results/e20/terminal_fault_check.json | yes |
| `\NtrajErrMax` | 6.1 | results/e20/summary.json | no |
| `\NconeMs` | 0.18 | results/e25/delay_margin_wa_k20_d0.5_w4.json | yes |
| `\NconeDmax` | 636 | results/e25/delay_margin_wa_k20_d0.5_w4.json | yes |
| `\NssWa` | 46 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | yes |
| `\NssWaBad` | 48 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | yes |
| `\NssWaT` | 42 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | yes |
| `\NssWaTBad` | 44 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | no |
| `\NssWaW` | 62 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | yes |
| `\NssWaWBad` | 64 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | no |
| `\NssWrFive` | 118 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | yes |
| `\NssWrFiveBad` | 120 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | yes |
| `\NssWrThree` | $\geq$200 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | no |
| `\NssWrTwo` | $\geq$200 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | yes |
| `\NssKnMain` | $\geq$300 | results/e25/delay_smallsig_hz50.json | yes |
| `\NssDt` | 1 | experiments/e25/delay_smallsig.py DT (method constant) | yes |
| `\NknMainLogdet` | -32.3 | results/e25/kn24_q0.02_P.npy (-log det P) | yes |
| `\NknMainNorm` | 36.4 | results/e25/delay_smallsig_hz50.json | yes |
| `\NknN` | 7 | results/e25/delay_smallsig_hz50.json | no |
| `\NknGridMax` | 300 | results/e25/delay_smallsig_hz50.json | no |
| `\NssGridMax` | 200 | results/e25/delay_smallsig_hz50.json at commit ba7c498 | no |
| `\NdWaZero` | 462 | results/e22/cctdelay_k60_tau0_pmu50.json | yes |
| `\NdWaFifty` | 0 | results/e22/cctdelay_k60_tau50_pmu50.json | yes |
| `\NdWaHundred` | 0 | results/e22/cctdelay_k60_tau100_pmu50.json | no |
| `\NdWaTwoHundred` | 0 | results/e22/cctdelay_k60_tau200_pmu50.json | no |
| `\NdWaThreeHundred` | 0 | results/e22/cctdelay_k60_tau300_pmu50.json | no |
| `\NdWrTwoZero` | 401 | results/e22/cctdelay_wr_k60d07_a0.2_tau0.json | no |
| `\NdWrTwoHundred` | 376 | results/e22/cctdelay_wr_k60d07_a0.2_tau100.json | no |
| `\NdWrTwoOneFifty` | 375 | results/e22/cctdelay_wr_k60d07_a0.2_tau150.json | yes |
| `\NdWrThreeZero` | 409 | results/e22/cctdelay_wr_k60d07_a0.3_tau0.json | no |
| `\NdWrThreeHundred` | 376 | results/e22/cctdelay_wr_k60d07_a0.3_tau100.json | no |
| `\NdWrThreeOneFifty` | 374 | results/e22/cctdelay_wr_k60d07_a0.3_tau150.json | no |
| `\NdWrFiveZero` | 422 | results/e22/cctdelay_wr_k60d07_a0.5_tau0.json | no |
| `\NdWrFiveHundred` | 377 | results/e22/cctdelay_wr_k60d07_a0.5_tau100.json | no |
| `\NdWrFiveOneFifty` | 0 | results/e22/cctdelay_wr_k60d07_a0.5_tau150.json | no |
| `\NwrTwoDBetter` | 19 | results/e22/cctdelay_wr_k60d07_a0.2_tau150.json vs cct_wa_k0_d0.5_w4.json | yes |
| `\NwrTwoDWorse` | 0 | results/e22/cctdelay_wr_k60d07_a0.2_tau150.json vs cct_wa_k0_d0.5_w4.json | yes |
| `\NwrTwoDGainLo` | 3 | results/e22/cctdelay_wr_k60d07_a0.2_tau150.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrTwoDGainHi` | 89 | results/e22/cctdelay_wr_k60d07_a0.2_tau150.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrTwoDWorseBuses` | none | results/e22/cctdelay_wr_k60d07_a0.2_tau150.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrThreeDBetter` | 17 | results/e22/cctdelay_wr_k60d07_a0.3_tau150.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrThreeDWorse` | 3 | results/e22/cctdelay_wr_k60d07_a0.3_tau150.json vs cct_wa_k0_d0.5_w4.json | yes |
| `\NwrThreeDGainLo` | 2 | results/e22/cctdelay_wr_k60d07_a0.3_tau150.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrThreeDGainHi` | 90 | results/e22/cctdelay_wr_k60d07_a0.3_tau150.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrThreeDWorseBuses` | 23, 35, 36 | results/e22/cctdelay_wr_k60d07_a0.3_tau150.json vs cct_wa_k0_d0.5_w4.json | yes |
| `\NwrFiveDBetter` | 20 | results/e22/cctdelay_wr_k60d07_a0.5_tau100.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrFiveDWorse` | 2 | results/e22/cctdelay_wr_k60d07_a0.5_tau100.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrFiveDGainLo` | 3 | results/e22/cctdelay_wr_k60d07_a0.5_tau100.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrFiveDGainHi` | 118 | results/e22/cctdelay_wr_k60d07_a0.5_tau100.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NwrFiveDWorseBuses` | 33, 36 | results/e22/cctdelay_wr_k60d07_a0.5_tau100.json vs cct_wa_k0_d0.5_w4.json | no |
| `\NpmuHz` | 50 | results/e22/cctdelay_k60_tau50_pmu50.json | yes |
| `\NhaveWN` | 0 | results/e22/wn_kn*_q*.json present? | yes |
| `\NwnName` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | yes |
| `\NwnLogdet` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | yes |
| `\NwnPivots` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | no |
| `\NwnCertMin` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | yes |
| `\NwnSimMin` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | no |
| `\NwnSimMed` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | no |
| `\NwnDZero` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | yes |
| `\NwnDHundred` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | yes |
| `\NwnDOneFifty` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | yes |
| `\NwnDTwoFifty` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | yes |
| `\NwnDBetter` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | yes |
| `\NwnDWorse` | \textbf{pending} | pending: results/e22/wn_kn*_q*.json and companions | yes |
| `\NlsN` | 16 | results/e16/load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json | yes |
| `\NlsProved` | 300 | results/e16/load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json | yes |
| `\NlsProvedAll` | 16 | results/e16/load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json | no |
| `\NlsNext` | 600 | results/e16/load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json | yes |
| `\NlsNextSurvive` | 16 | results/e16/load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json | yes |
| `\NlsVpreMax` | 0.25 | results/e16/load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json | yes |
| `\NlsFreq` | 13 | results/e16/load_step_droop_b0.1_3-4-7-8-15-16-18-20-21-23-24-25-26-27-28-29.json | no |
| `\NeSeventeenLevel` | 0.025 | results/e17/e17_kaggle_summary.json | yes |
| `\NeSeventeenAlpha` | 1.7 | results/e17/e17_kaggle_summary.json | yes |
| `\NeSeventeenCells` | 332,535 | results/e17/e17_kaggle_summary.json | yes |

Generated tables: bus_table.tex (results/e16/cct_bus.json, results/e19/cct19.json, results/e22/cct_wa_k60_d0.5_w4.json, results/e24/summary.json), lines_table.tex (results/e16/cct_lines_b*.json), kappa_table.tex (results/e16/cct_bus_k*.json), kn_table.tex (results/e25/delay_smallsig_hz50.json, kn*_P.npy), wn_table.tex (pending results/e22/wn_*).
