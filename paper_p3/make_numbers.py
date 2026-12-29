"""Generate all numeric macros used by Paper 3 from repository result files.

The paper deliberately keeps measured values out of main.tex. This script is
the single translation layer from the checked-in JSON results to LaTeX.
"""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def read_json(relative: str):
    with (ROOT / relative).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sig(value: float, digits: int = 3) -> str:
    if value == 0:
        return "0"
    exponent = int(math.floor(math.log10(abs(value))))
    decimals = max(0, digits - exponent - 1)
    text = f"{value:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def pct(value: float, digits: int = 1) -> str:
    text = f"{100.0 * value:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def ms(value_seconds: float) -> str:
    scaled = 1000.0 * value_seconds
    rounded = round(scaled)
    return str(int(rounded)) if abs(rounded - scaled) < 1e-8 else sig(scaled)


def sci(value: float, digits: int = 3) -> str:
    if value == 0:
        return "0"
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10.0 ** exponent)
    mantissa_text = sig(mantissa, digits)
    return rf"\ensuremath{{{mantissa_text}\times 10^{{{exponent}}}}}"


macros: dict[str, str] = {}
sources: dict[str, str] = {}


def add(name: str, value: str, source: str) -> None:
    macros[name] = value
    sources[name] = source


quad = read_json("results/e13/quad_cert.json")
quad_by_buses = {tuple(row["buses"]): row for row in quad}
quad_6 = quad_by_buses[(4, 5, 9)]
quad_10 = quad_by_buses[(3, 4, 5, 8, 9)]
rho_probe = read_json("results/e13/rho_probe_6d_all.json")
metric = [row for row in rho_probe if row["variant"] == "metric"]
cui1 = read_json("results/e13/rho_probe_6d_cui1_final.json")
roa6 = read_json("results/e14/roa_4_5_9.json")
roa10 = read_json("results/e14/roa_3_4_5_8_9_result.json")

e16_lmi = read_json("results/e16/adapt_b0.1_d0.7_w0.6_aw.json")
e16_check = read_json("results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json")
e16_cct = read_json("results/e16/cct_bus.json")
e16_rows = e16_cct["rows"]
e16_cert = [row["cert_sector_adaptive_b0.1"] for row in e16_rows]

gamma = read_json("results/e22/wa_k20_d0.5_w4_gamma.json")
residual = read_json("results/e22/wa_k20_d0.5_w4_residual_g0.5.json")
residual_cct = read_json("results/e22/cct_wa_k20_resid_g0.5.json")["rows"]
baseline_cct = read_json("results/e22/cct_wa_k20_d0.5_w4.json")["rows"]
residual_delta_ms = [
    1000.0 * (residual_cct[index]["sim_cct_s"] - baseline_cct[index]["sim_cct_s"])
    for index in range(len(residual_cct))
]
positive_delta = [value for value in residual_delta_ms if value > 0]

e24b = read_json("results/e24b/summary.json")
e24b_dt = e24b["_dt_check_e24_headline"]


# Method constants are macros too, so main.tex has no typed numerical method
# settings. They are implementation constants, not measured results.
add("NBranchBase", "3", "TEN_D_PLAN.md, branch-count complexity statement")
add("NVerifierLow", "4", "TEN_D_PLAN.md, verifier dimensionality statement")
add("NVerifierHigh", "6", "TEN_D_PLAN.md, verifier dimensionality statement")
add("NIntervalDigits", "30", "experiments/e16/lure_q.py, interval precision setting")
add("NIntegrOrder", "10", "validated integration implementation, Taylor order setting")

add("NState", str(len(e16_lmi["rel_angle_extent_rad"]) + len(e16_lmi["freq_extent_hz"])), "results/e16/adapt_b0.1_d0.7_w0.6_aw.json")
add("NMachine", str(len(e16_lmi["freq_extent_hz"])), "results/e16/adapt_b0.1_d0.7_w0.6_aw.json")
add("NBus", str(len(e16_rows)), "results/e16/cct_bus.json")
add("NDirs", str(e16_check["directions"]), "results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json")
add("NEPivots", str(e16_lmi["verified"]["lmi_pivots_ok"]), "results/e16/adapt_b0.1_d0.7_w0.6_aw.json")
add("NEBeta", sig(e16_lmi["beta"]), "results/e16/adapt_b0.1_d0.7_w0.6_aw.json")
add("NCoverage", pct(e16_check["coverage_e16_median"]), "results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json")
add("NCoverageMin", pct(e16_check["coverage_e16_min"]), "results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json")
add("NCoverageMax", pct(e16_check["coverage_e16_max"]), "results/e16/check_adapt_P_b0.1_d0.7_w0.6_aw.json")
add("NCctMin", ms(min(e16_cert)), "results/e16/cct_bus.json")
add("NCctMax", ms(max(e16_cert)), "results/e16/cct_bus.json")
add("NCctRatio", pct(e16_cct["summary"]["sector_adaptive_b0.1"]["median_ratio"]), "results/e16/cct_bus.json")

add("NGamma", sig(gamma["gamma_proved"]), "results/e22/wa_k20_d0.5_w4_gamma.json")
add("NGammaPivots", str(gamma["log"][-1]["verify"]["pivots"]), "results/e22/wa_k20_d0.5_w4_gamma.json")
add("NGammaSteps", str(len(gamma["log"])), "results/e22/wa_k20_d0.5_w4_gamma.json")
add("NGammaBeta", sig(gamma["beta"]), "results/e22/wa_k20_d0.5_w4_gamma.json")
add("NResidualGamma", sig(residual["lip_bound"]), "results/e22/wa_k20_d0.5_w4_residual_g0.5.json")
add("NResidualHidden", str(residual["hidden"]), "results/e22/wa_k20_d0.5_w4_residual_g0.5.json")
add("NResidualEpochs", str(residual["epochs"]), "results/e22/wa_k20_d0.5_w4_residual_g0.5.json")
add("NResidualChanged", str(len(positive_delta)), "results/e22/cct_wa_k20_resid_g0.5.json vs results/e22/cct_wa_k20_d0.5_w4.json")
add("NResidualShorter", str(sum(value < 0 for value in residual_delta_ms)), "results/e22/cct_wa_k20_resid_g0.5.json vs results/e22/cct_wa_k20_d0.5_w4.json")
add("NResidualGainMin", ms(min(positive_delta) / 1000.0), "results/e22/cct_wa_k20_resid_g0.5.json vs results/e22/cct_wa_k20_d0.5_w4.json")
add("NResidualGainMax", ms(max(positive_delta) / 1000.0), "results/e22/cct_wa_k20_resid_g0.5.json vs results/e22/cct_wa_k20_d0.5_w4.json")

add("NQuadRhoSix", sci(quad_6["rho"]), "results/e13/quad_cert.json")
add("NQuadExtentSixMin", pct(quad_6["min_extent_frac_of_half"]), "results/e13/quad_cert.json")
add("NQuadExtentSixMax", pct(quad_6["max_extent_frac_of_half"]), "results/e13/quad_cert.json")
add("NQuadRhoTen", sci(quad_10["rho"]), "results/e13/quad_cert.json")
add("NQuadExtentTenMin", pct(quad_10["min_extent_frac_of_half"]), "results/e13/quad_cert.json")
add("NQuadExtentTenMax", pct(quad_10["max_extent_frac_of_half"]), "results/e13/quad_cert.json")
add("NMetricSeeds", str(len(metric)), "results/e13/rho_probe_6d_all.json")
add("NMetricViolationDistMin", pct(min(row["lowest_V_violation_dist_frac"] for row in metric), 0), "results/e13/rho_probe_6d_all.json")
add("NMetricViolationDistMax", pct(max(row["lowest_V_violation_dist_frac"] for row in metric), 0), "results/e13/rho_probe_6d_all.json")
add("NMetricShareMin", pct(min(row["box_share_inside_rho_hat"] for row in metric), 2), "results/e13/rho_probe_6d_all.json")
add("NMetricShareMax", pct(max(row["box_share_inside_rho_hat"] for row in metric), 2), "results/e13/rho_probe_6d_all.json")
add("NCuiViolMin", str(min(row["n_genuine_violations_found"] for row in cui1)), "results/e13/rho_probe_6d_cui1_final.json")
add("NCuiViolMax", str(max(row["n_genuine_violations_found"] for row in cui1)), "results/e13/rho_probe_6d_cui1_final.json")
add("NCuiDistMin", pct(min(row["lowest_V_violation_dist_frac"] for row in cui1), 0), "results/e13/rho_probe_6d_cui1_final.json")
add("NCuiDistMax", pct(max(row["lowest_V_violation_dist_frac"] for row in cui1), 0), "results/e13/rho_probe_6d_cui1_final.json")

add("NROASteps", str(roa6["steps"]), "results/e14/roa_4_5_9.json")
add("NROASixDim", str(roa6["dim"]), "results/e14/roa_4_5_9.json")
add("NROASixBox", pct(roa6["alpha_box_inside_sublevel"]), "results/e14/roa_4_5_9.json")
add("NROASixQuad", pct(roa6["quad_geo_extent"]), "results/e14/roa_4_5_9.json")
add("NROASixPGD", sci(roa6["pgd_min_F_inside"]), "results/e14/roa_4_5_9.json")
add("NROATenDim", str(roa10["dim"]), "results/e14/roa_3_4_5_8_9_result.json")
add("NROATenBox", pct(roa10["alpha_box_inside_sublevel"]), "results/e14/roa_3_4_5_8_9_result.json")
add("NROATenPGD", sig(roa10["pgd_min_F_inside"]), "results/e14/roa_3_4_5_8_9_result.json")

add("NRefineDrop", sig(e24b_dt["droop_max_abs_change_ms"]), "results/e24b/summary.json")
add("NRefineWideMin", sig(e24b_dt["k60_change_ms_min"]), "results/e24b/summary.json")
add("NRefineWideMax", sig(e24b_dt["k60_change_ms_max"]), "results/e24b/summary.json")


# ==== E34: non-grid 6-DOF manipulator benchmark (sector LMI + interval Cholesky vs box BnB)
manip_src = "results/e34/summary.json"
manip = read_json(manip_src)
mrows = manip["rows"]
manip_bnb_cap = 5.0
add("NManipN", str(len(mrows)), manip_src)
add("NManipStateMin", str(min(r["state_dim"] for r in mrows)), manip_src)
add("NManipStateMax", str(max(r["state_dim"] for r in mrows)), manip_src)
add("NManipSynthMin", f"{min(r['synthesis_wall_time_s'] for r in mrows):.2f}", manip_src)
add("NManipSynthMax", f"{max(r['synthesis_wall_time_s'] for r in mrows):.2f}", manip_src)
add("NManipPivMin", str(min(r["interval_pivots"] for r in mrows)), manip_src)
add("NManipPivMax", str(max(r["interval_pivots"] for r in mrows)), manip_src)
add("NManipPassed", str(sum(1 for r in mrows if r["interval_passed"])), manip_src)
add("NManipBnbTimeouts", str(sum(1 for r in mrows if r["bnb_timeout"])), manip_src)
add("NManipBnbCap", f"{manip_bnb_cap:g}", "experiments/e34/manipulator_benchmark.py timeout_s default (method constant)")
add("NManipTorqueMax", f"{manip['torque_max']:g}", manip_src)
add("NManipBeta", f"{manip['beta']:g}", manip_src)
add("NManipTotal", f"{manip['total_wall_time_s']:.0f}", manip_src)

_mt = [r"% Generated by paper_p3/make_numbers.py from results/e34/summary.json.",
       r"\begin{table*}[t]\centering\small",
       r"\caption{Non-grid benchmark: normalized 6-DOF rigid-chain manipulator with torque saturation. "
       r"Sector cone is one convex Q-form per box with a 50-digit interval Cholesky check. "
       r"The baseline is an interval box branch-and-bound on the same decrease inequality with a "
       r"\NManipBnbCap\,s cap.}\label{tab:manip}",
       r"\begin{tabular}{rrrrrrc}", r"\toprule",
       r"state dim & LMI vars & pivots & synthesis (s) & interval & B\&B (s) & B\&B result\\", r"\midrule"]
for r in mrows:
    status = "timeout" if r["bnb_timeout"] else ("complete" if r["bnb_completed"] else "unfinished")
    _mt.append(f"{r['state_dim']} & {r['lmi_variables']} & {r['interval_pivots']} & "
               f"{r['synthesis_wall_time_s']:.2f} & {'pass' if r['interval_passed'] else 'fail'} & "
               f"{r['bnb_runtime_s']:.1f} & {status}\\\\")
_mt += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(OUT / "manip_table.tex").write_text("\n".join(_mt) + "\n", encoding="utf-8")


def write_numbers() -> None:
    lines = ["% Generated by paper_p3/make_numbers.py. Do not edit by hand."]
    for name, value in macros.items():
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    source_lines = ["Generated by paper_p3/make_numbers.py", ""]
    for name, value in macros.items():
        source_lines.append(rf"\{name} = {value} <- {sources[name]}")
    (OUT / "numbers_sources.txt").write_text("\n".join(source_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_numbers()
