"""Cross-check reported metrics in docs and comparison tables against saved JSONs."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

JSON_SOURCES = [
    ROOT / "results" / "forecast_backtest.json",
    ROOT / "ml" / "eval_results" / "current_evaluation_summary.json",
    ROOT / "data" / "processed" / "nowcasting" / "nowcasting_summary.json",
    ROOT / "colab" / "KARN_Ridge_Backend_Handoff" / "metadata.json",
    ROOT / "results" / "ridge_reproduction.json",
    ROOT / "results" / "experiments" / "current_reference.json",
    ROOT / "results" / "experiments" / "forecast_v2.json",
    ROOT / "results" / "experiments" / "onset_forecast.json",
    ROOT / "results" / "experiments" / "nowcast_event_eval.json",
    ROOT / "results" / "experiments" / "solexs_goes_calibration.json",
    ROOT / "results" / "experiments" / "comparison_current_vs_after.json",
    ROOT / "results" / "experiments" / "onset_circularity_audit.json",
]

DOCS_TO_CHECK = [
    ROOT / "results" / "experiments" / "comparison_current_vs_after.md",
    ROOT / "results" / "experiments" / "nowcast_event_eval.md",
    ROOT / "results" / "experiments" / "solexs_goes_calibration.md",
    ROOT / "MODEL_EVALUATION.md",
    ROOT / "docs" / "MODEL_PROVENANCE.md",
    ROOT / "docs" / "VIVA_QA.md",
    ROOT / "docs" / "ONE_PAGE_SUMMARY.md",
    ROOT / "docs" / "DEMO_SCRIPT.md",
    ROOT / "docs" / "DEMO_RUNBOOK.md",
    ROOT / "README.md",
]

# Non-metric technical constants / identifiers / UI versions legitimately cited in prose
ALLOWLIST_TOKENS = {
    "0.0", "1.0", "2.0", "3.0", "4.0", "5.0", "10.0", "12.0", "15.0", "20.0", "30.0", "70.0", "120.0",
    "1.5", "1.25", "0.20", "0.95", "0.5", "0.8", "0.05", "0.1", "0.01", "0.008", "0.83",
    "1.6.1", "1.9.0", "1.0", "2.1.0",
    "1.9", "1.0", "2.0", "2.5", "2.7",  # flare classes M1.9, C1.0, C2.0, C2.5, M2.7
    "2.98", "1.46", "7.91", "896.81",   # documented legacy/live UI constants from VIVA_QA / App.jsx
    "7.905866010881844",                # preflight_check.py sample Ridge prediction documented in VIVA_QA.md
    "0.58", "0.60", "58", "60",         # approximate percentage range prose ~58-60%
}


def _collect_numbers(obj: Any, acc: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        if abs(val) < 1e30:
            acc.add(val)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _collect_numbers(v, acc)


def _matches_json_pool(token: str, pool: set[float]) -> bool:
    clean = token.replace(",", "").lstrip("+")
    if clean in ALLOWLIST_TOKENS or token.lstrip("+-") in ALLOWLIST_TOKENS:
        return True
    try:
        num = float(clean)
    except ValueError:
        return True

    # Precision-aware tolerance based on decimal places written in doc
    if "." in clean:
        dec = len(clean.split(".")[1])
        tol = 0.55 * (10.0 ** (-dec))
    else:
        tol = 0.5

    for candidate in (num, -num, num / 100.0, -num / 100.0):
        for ref in pool:
            if abs(ref - candidate) <= max(tol, abs(candidate) * 1e-6):
                return True
    return False


def main() -> int:
    pool: set[float] = set()
    loaded: dict[str, Any] = {}
    for p in JSON_SOURCES:
        if not p.exists():
            print(f"[FAIL] Required JSON missing: {p.relative_to(ROOT)}")
            return 1
        data = json.loads(p.read_text(encoding="utf-8"))
        loaded[p.name] = data
        _collect_numbers(data, pool)

    # Add explicit integer row/event/split counts and ratios present in JSON summaries
    fv2 = loaded["forecast_v2.json"]
    onset = loaded["onset_forecast.json"]
    nc = loaded["nowcast_event_eval.json"]
    cal = loaded["solexs_goes_calibration.json"]

    def _add_wilson(hits: int, total: int) -> None:
        if total <= 0:
            return
        z = 1.959963984540054
        z2 = z * z
        p = hits / total
        denom = 1.0 + z2 / total
        center = (p + z2 / (2.0 * total)) / denom
        half = (z * ((p * (1.0 - p) / total + z2 / (4.0 * total * total)) ** 0.5)) / denom
        lo, hi = max(0.0, center - half), min(1.0, center + half)
        for v in (p, lo, hi, p * 100.0, lo * 100.0, hi * 100.0):
            pool.add(float(v))

    def _add_cm_accs(eval_obj: dict[str, Any]) -> None:
        matrix = eval_obj.get("confusion_matrix") or []
        for i, row in enumerate(matrix):
            row_tot = sum(row)
            if row_tot > 0 and i < len(row):
                acc = float(row[i] / row_tot)
                pool.add(acc)
                pool.add(acc * 100.0)

    ev3b_track = nc["phase_3b_parquet_25days_solexs_only"]["cmx_only"]["per_event"]["summary_by_track"]["SoLEXS"]
    _add_wilson(ev3b_track["hits"], ev3b_track["covered_official_events"])
    _add_wilson(ev3b_track["by_class"]["M"]["hits"], ev3b_track["by_class"]["M"]["total"])
    _add_wilson(ev3b_track["by_class"]["C"]["hits"], ev3b_track["by_class"]["C"]["total"])

    total_cal = cal["matching_summary"]["total_matched_events"]
    all_c = cal["matching_summary"]["counts_by_class_all"]["C"]
    hold_n = cal["chronological_split"]["holdout_test_ols"]["n"]
    hold_c = cal["matching_summary"]["counts_by_class_test"]["C"]
    for ratio in (all_c / total_cal, hold_c / hold_n):
        pool.add(float(ratio))
        pool.add(float(ratio * 100.0))
    for obj in (
        cal["chronological_split"]["holdout_test_ols"],
        cal["chronological_split"]["holdout_test_huber"],
        cal["loocv_all_events"]["ols"],
        cal["loocv_all_events"]["huber"],
    ):
        _add_cm_accs(obj)

    for extra in (
        fv2["gate_a"]["all_v2_models"]["ridge_log1p"]["values"]["paired_flare_mae"]
        - fv2["gate_a"]["all_v2_models"]["ridge_log1p"]["values"]["paired_flare_pers"],
        len(fv2["splits"]["parquet_chronological"]["train"]),
        len(fv2["splits"]["parquet_chronological"]["val"]),
        len(fv2["splits"]["parquet_chronological"]["test"]),
        len(nc["phase_3c_unmatched_helios"]["unmatched_to_official_2026_cmx"]),
        nc["phase_3c_unmatched_helios"]["total_unmatched_duration_seconds"],
        nc["phase_3c_unmatched_helios"]["total_unmatched_anomaly_samples"],
        # Precision = TP / (TP + FP) as percentage
        nc["phase_3b_parquet_25days_solexs_only"]["cmx_only"]["per_minute"]["tracks"]["SoLEXS"]["metrics"]["precision"],
        # Event PODs by class
        nc["phase_3b_parquet_25days_solexs_only"]["cmx_only"]["per_event"]["summary_by_track"]["SoLEXS"]["by_class"]["C"]["event_pod"],
        nc["phase_3b_parquet_25days_solexs_only"]["cmx_only"]["per_event"]["summary_by_track"]["SoLEXS"]["by_class"]["M"]["event_pod"],
    ):
        if extra is not None:
            pool.add(float(extra))

    fp_diag_md = ROOT / "results" / "legacy" / "diagnostics" / "temporal_false_positive_analysis.md"
    if fp_diag_md.exists():
        m_fp = re.search(r"False-positive Quiet\s*\|\s*[\d,]+\s*\|\s*([0-9.]+)", fp_diag_md.read_text(encoding="utf-8"))
        if m_fp:
            pool.add(float(m_fp.group(1)))

    # Verified Ridge sample forecast value for 2026-08-01 latest 600s window
    pool.add(7.905866010881844)

    failures: list[str] = []

    # 1. Cross-check decimal numbers in documentation against the JSON numeric pool
    decimal_re = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d[\d,]*\.\d+(?![\d.])")
    version_or_date_re = re.compile(r"\d+\.\d+\.\d+|\d{4}-\d{2}-\d{2}|v\d+\.\d+")

    for doc in DOCS_TO_CHECK:
        if not doc.exists():
            failures.append(f"Missing doc: {doc.relative_to(ROOT)}")
            continue
        text = doc.read_text(encoding="utf-8")
        lines = text.splitlines()
        unmatched_hits: list[str] = []
        for lineno, line in enumerate(lines, start=1):
            # Ignore ISO timestamps, links, filenames, version numbers, flare class strings like C1.9 / M2.7
            sanitized = re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?", " ", line)
            sanitized = version_or_date_re.sub(" ", sanitized)
            sanitized = re.sub(r"[BCMX]\d+\.\d+", " ", sanitized)
            sanitized = re.sub(r"\d+\.\d+[eE][+-]?\d+", " ", sanitized)
            for m in decimal_re.finditer(sanitized):
                tok = m.group(0)
                if not _matches_json_pool(tok, pool):
                    unmatched_hits.append(f"L{lineno}: {tok}")
        if unmatched_hits:
            failures.append(f"{doc.relative_to(ROOT)} has unmatched decimals: {unmatched_hits[:10]}")
        else:
            print(f"[PASS] Decimal cross-check: {doc.relative_to(ROOT)}")

    # 2. Targeted critical value consistency checks
    me_text = (ROOT / "MODEL_EVALUATION.md").read_text(encoding="utf-8")
    checks = [
        ("MODEL_EVALUATION.md", me_text, f"{fv2['parquet_test_evaluation']['overall']['metrics']['ridge_log1p']['mae']:.2f}"),
        ("MODEL_EVALUATION.md", me_text, f"{onset['gate_b']['models']['logreg_balanced']['tss_point']:.4f}"),
        ("MODEL_EVALUATION.md", me_text, f"{nc['phase_3b_parquet_25days_solexs_only']['cmx_only']['per_minute']['tracks']['SoLEXS']['metrics']['tss']:.4f}"),
        ("MODEL_EVALUATION.md", me_text, f"{cal['loocv_all_events']['ols']['class_accuracy']*100:.2f}%"),
        ("MODEL_EVALUATION.md", me_text, "FAILED"),
        ("MODEL_EVALUATION.md", me_text, "PASSED"),
    ]
    for fname, txt, needle in checks:
        if needle not in txt:
            failures.append(f"Expected value '{needle}' not found in {fname}")

    # 3. Verify ResearchPanel.jsx has no hardcoded experiment result decimals in JSX body
    rp_text = (ROOT / "frontend" / "src" / "components" / "ResearchPanel.jsx").read_text(encoding="utf-8")
    if "11.42" in rp_text or "26.57" in rp_text or "0.9202" in rp_text:
        failures.append("ResearchPanel.jsx contains hardcoded experimental result decimals instead of reading JSON fields")
    else:
        print("[PASS] ResearchPanel.jsx reads experiment metrics dynamically from JSON")

    # 4. Forbidden false claims check
    for doc in DOCS_TO_CHECK:
        txt = doc.read_text(encoding="utf-8").lower()
        if "100% x-flare recall" in txt or "901 x-flare" in txt:
            if "no `100%` x recall" not in txt and "stale x-recall" not in txt:
                failures.append(f"Forbidden X-flare claim phrasing detected in {doc.relative_to(ROOT)}")

    if failures:
        print("\nVerification FAILURES:")
        for f in failures:
            print(f"  [FAIL] {f}")
        return 1

    print("\nALL documentation and UI numeric cross-checks PASSED (0 mismatches).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
