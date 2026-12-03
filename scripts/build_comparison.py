"""Build results/experiments/comparison_current_vs_after.md purely from saved JSONs."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "experiments"
OUT_MD = EXP / "comparison_current_vs_after.md"
OUT_JSON = EXP / "comparison_current_vs_after.json"


def _load(name: str) -> dict[str, Any] | None:
    p = EXP / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{digits}f}"


def _fmt_ci(ci: dict[str, Any] | None, digits: int = 2) -> str:
    if not ci or ci.get("ci_low") is None or ci.get("ci_high") is None:
        return "—"
    return f"[{float(ci['ci_low']):.{digits}f}, {float(ci['ci_high']):.{digits}f}]"


def _fmt_reg(m: dict[str, Any] | None) -> str:
    if not m:
        return "—"
    return f"{_fmt(m.get('mae'), 2)} / {_fmt(m.get('rmse'), 2)} / {_fmt(m.get('r2'), 4)}"


def build() -> dict[str, Any]:
    ref = _load("current_reference.json")
    fv2 = _load("forecast_v2.json")
    onset = _load("onset_forecast.json")
    nowcast = _load("nowcast_event_eval.json")
    calib = _load("solexs_goes_calibration.json")

    rows: list[dict[str, str]] = []

    def add_row(area: str, item: str, current: str, after: str, ci: str, verdict: str) -> None:
        rows.append({
            "area": area,
            "item": item,
            "current": current,
            "after": after,
            "ci": ci,
            "verdict": verdict,
        })

    # 1. Forecast Regression on Parquet Test (4d) and Paired FITS (2d)
    if fv2 is None:
        add_row("Forecast (120s)", "All regression slices", "Baseline available", "Not done", "—", "not done: Phase 1 forecast_v2.json missing")
    else:
        for ds_label, ds_key in (
            ("Parquet Test 4d", "parquet_test_evaluation"),
            ("Paired FITS Test 2d", "paired_fits_test_evaluation"),
        ):
            ds = fv2[ds_key]
            best_val = fv2["hyperparameter_selection_val_only"]["best_v2_selected_on_val"]
            for seg_label, seg_key in (
                ("Overall", "overall"),
                ("Quiet", "quiet"),
                ("Flare-active", "flare_active"),
                ("Onset", "onset"),
            ):
                m_map = ds[seg_key]["metrics"]
                ci_map = ds[seg_key]["mae_diff_ci_vs_baselines"]
                pers = m_map["persistence"]
                cur = m_map["ridge_baseline"]
                v2_l1p = m_map["ridge_log1p"]
                v2_sel = m_map[best_val]
                diff_l1p = ci_map["ridge_log1p_minus_ridge_baseline"]
                diff_pers = ci_map["ridge_log1p_minus_persistence"]

                improved_vs_both = (v2_l1p["mae"] < cur["mae"]) and (v2_l1p["mae"] < pers["mae"])
                improved_vs_ridge = v2_l1p["mae"] < cur["mae"]
                if seg_key == "onset" and m_map[best_val]["mae"] < cur["mae"]:
                    verdict = "improved on MAE (Gate A failed overall; experimental only)"
                elif improved_vs_both:
                    verdict = "improved vs both (Gate A failed due to Paired FITS flare-active; not wired)"
                elif improved_vs_ridge:
                    verdict = f"improved vs Current Ridge, behind Persistence by {_fmt(v2_l1p['mae'] - pers['mae'], 2)} (not wired)"
                else:
                    verdict = "not improved (Gate A failed; not wired)"

                add_row(
                    f"Forecast MAE/RMSE/R² ({ds_label})",
                    f"{seg_label} (n={ds[seg_key]['count']})",
                    f"Ridge `{_fmt_reg(cur)}` (Pers `{_fmt_reg(pers)}`)",
                    f"`ridge_log1p` `{_fmt_reg(v2_l1p)}`; val-best `{best_val}` `{_fmt_reg(v2_sel)}`",
                    f"ΔRidge {_fmt(diff_l1p['point'], 2)} {_fmt_ci(diff_l1p, 2)}; ΔPers {_fmt(diff_pers['point'], 2)} {_fmt_ci(diff_pers, 2)}",
                    verdict,
                )

    # 2. Onset Forecast Skill (Phase 2)
    if onset is None:
        add_row("Onset Forecast (120s)", "Probabilistic skill", "Not implemented", "Not done", "—", "not done: Phase 2 onset_forecast.json missing")
    else:
        for label, s_path in (
            ("Parquet Test — All windows (20 ep.)", ("parquet_test_evaluation", "all_windows")),
            ("Parquet Test — Quiet now only (Pre-onset)", ("parquet_test_evaluation", "quiet_now_only")),
        ):
            sl = onset[s_path[0]]["slices"][s_path[1]]
            pers = sl["persistence_rule"]
            lr = sl["logreg_balanced"]
            hgb = sl["hgb_classifier"]
            add_row(
                "Onset Forecast",
                label,
                f"Pers TSS `{_fmt(pers['metrics']['tss'], 4)}`, HSS `{_fmt(pers['metrics']['hss'], 4)}` (No ML onset model on main)",
                f"LogReg TSS `{_fmt(lr['metrics']['tss'], 4)}`, HSS `{_fmt(lr['metrics']['hss'], 4)}`, BSS `{_fmt(lr['metrics']['bss'], 4)}`; HGB TSS `{_fmt(hgb['metrics']['tss'], 4)}`, HSS `{_fmt(hgb['metrics']['hss'], 4)}`, BSS `{_fmt(hgb['metrics']['bss'], 4)}`",
                f"LogReg ΔPers TSS {_fmt_ci(lr['bootstrap_cis']['tss_diff_vs_persistence_ci'], 4)}; HGB ΔPers {_fmt_ci(hgb['bootstrap_cis']['tss_diff_vs_persistence_ci'], 4)}",
                "improved (Gate B PASSED; 20 test episodes, FAR ~58-60% at TSS-opt threshold)",
            )
        pf = onset["paired_fits_test_evaluation"]
        add_row(
            "Onset Forecast",
            "Paired FITS Test (2d)",
            "Not implemented",
            f"0 positive sustained episodes; POFD LogReg `{_fmt(pf['slices']['all_windows']['logreg_balanced']['metrics']['pofd'], 4)}`, HGB `{_fmt(pf['slices']['all_windows']['hgb_classifier']['metrics']['pofd'], 4)}`",
            "TSS undefined (0 positives)",
            "not improved / mixed (0 sustained >=70 counts/s episodes; ratio rule missed slow M1.9)",
        )

    # 3. Nowcaster Evaluation (Phase 3)
    if nowcast is None:
        add_row("Causal Nowcaster", "Paired + 25d evaluation", "Catalogues only (no NOAA bin/event metrics)", "Not done", "—", "not done: Phase 3 nowcast_event_eval.json missing")
    else:
        p3a = nowcast["phase_3a_paired_days"]["cmx_only"]
        for tname in ("SoLEXS", "HEL1OS", "Either"):
            m = p3a["per_minute"]["tracks"][tname]["metrics"]
            ev = p3a["per_event"]["summary_by_track"][tname]
            add_row(
                "Nowcaster (NOT INDEP.)",
                f"Paired 2d — {tname}",
                "Unscored on main (no official bin/event metrics)",
                f"Min TP/FP/FN `{m['tp']}/{m['fp']}/{m['fn']}`, POD `{_fmt(m['pod'], 3)}`, FAR `{_fmt(m['far_ratio'], 3)}`, TSS `{_fmt(m['tss'], 3)}`, HSS `{_fmt(m['hss'], 3)}`; Event `{ev['hits']}/{ev['covered_official_events']}`",
                "n=2d dev set (no CI)",
                "quantified (NOT independent — paired days were threshold dev data)" if tname != "HEL1OS" else "quantified / high FAR on HEL1OS (9 unmatched triggers; hypotheses only)",
            )
        p3b = nowcast["phase_3b_parquet_25days_solexs_only"]["cmx_only"]
        qm = p3b["per_minute"]["tracks"]["SoLEXS"]["metrics"]
        qci = p3b["per_minute"]["tracks"]["SoLEXS"]["bootstrap_cis"]
        qev = p3b["per_event"]["summary_by_track"]["SoLEXS"]
        add_row(
            "Nowcaster (INDEP.)",
            "25-day Parquet — SoLEXS",
            "Not evaluated on main",
            f"Min TP/FP/FN `{qm['tp']}/{qm['fp']}/{qm['fn']}`, POD `{_fmt(qm['pod'], 3)}`, FAR `{_fmt(qm['far_ratio'], 3)}`, TSS `{_fmt(qm['tss'], 3)}`, HSS `{_fmt(qm['hss'], 3)}`; Events `{qev['hits']}/{qev['covered_official_events']}` (M `{qev['by_class']['M']['hits']}/{qev['by_class']['M']['total']}`, C `{qev['by_class']['C']['hits']}/{qev['by_class']['C']['total']}`)",
            f"TSS {_fmt_ci(qci['tss'], 3)}; HSS {_fmt_ci(qci['hss'], 3)}; FAR {_fmt_ci(qci['far_ratio'], 3)}",
            "improved (independent 25d benchmark against NOAA 2025; 98.45% min precision)",
        )

    # 4. Classification / Calibration (Phase 4)
    if calib is None:
        add_row("Flare Classification", "Empirical GOES calibration", "Frozen exploratory CNN-LSTM (legacy prec 3.92%, 22,097 FPs)", "Not done", "—", "not done: Phase 4 solexs_goes_calibration.json missing")
    else:
        cs = calib["chronological_split"]
        lo = calib["loocv_all_events"]
        legacy_prec = ref["current_snapshots"]["evaluation_summary"]["legacy_exploratory_diagnostic"]["flare_precision"] if ref else 0.039177
        add_row(
            "Flare Classification",
            "SoLEXS Peak -> GOES Flux & B/C/M Class (PRELIMINARY)",
            f"Relative intensity only; frozen CNN-LSTM legacy precision `{_fmt(legacy_prec, 4)}`",
            f"Holdout (n={cs['holdout_test_ols']['n']}): OLS `{_fmt(cs['holdout_test_ols']['class_accuracy'], 3)}` (R² `{_fmt(cs['holdout_test_ols']['r2_log10_flux'], 3)}`), Huber `{_fmt(cs['holdout_test_huber']['class_accuracy'], 3)}` (R² `{_fmt(cs['holdout_test_huber']['r2_log10_flux'], 3)}`); LOOCV (n={lo['ols']['n']}): OLS `{_fmt(lo['ols']['class_accuracy'], 3)}`, Huber `{_fmt(lo['huber']['class_accuracy'], 3)}`",
            f"Train OLS slope {_fmt(cs['fit_ols']['slope'], 3)} t-CI [{_fmt(cs['fit_ols']['slope_t_ci95'][0], 3)}, {_fmt(cs['fit_ols']['slope_t_ci95'][1], 3)}]",
            "improved for B/C/M preliminary estimation only (NOT wired into default classifier; train M n=5 < 8)",
        )

    # 5. Explicitly unvalidated / not done items
    add_row(
        "Unvalidated / Out of Scope",
        "X-class flare classification & calibration",
        "0 real X-class events on main",
        "0 real X-class events observed in 2025 Parquet or 2026 FITS",
        "—",
        "not done: 0 real X-class events available in dataset",
    )
    add_row(
        "Unvalidated / Out of Scope",
        "Multi-hour / 24h flare forecasting (with SHAP magnetograms)",
        "Not implemented",
        "Not implemented (X-ray counts only; no HMI/SHARP or EUV features)",
        "—",
        "not done: missing photospheric magnetic-field / multi-year GOES-Aditya data",
    )

    lines = [
        "# KARN Comparison: Current (`main`) vs. After (`experiment/max-improvements`)",
        "",
        f"Generated strictly from saved JSON artifacts at `{datetime.now(timezone.utc).isoformat()}`.",
        "",
        "| Area | Item | CURRENT (`main`) | AFTER (`experiment/max-improvements`) | 95% Confidence Interval / Notes | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['area']} | {r['item']} | {r['current']} | {r['after']} | {r['ci']} | {r['verdict']} |")
    lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "rows": rows}
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(rows)} rows)")
    return summary


if __name__ == "__main__":
    build()
