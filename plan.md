# KARN Stabilization & Provenance Plan

## Status
- Phase 1 complete: Ridge forecasting aligned to `solexs_flux` (`COUNTS`, counts/s) across inference, API, UI, and tests.
- Phase 2 complete: Backend/frontend ports unified on `8001`, unused Supabase artifacts removed, `requirements.txt` verified in a fresh venv with `scikit-learn==1.9.0` (`ml/validate_pipeline.py` passes).
- Phase 3 & 3b complete: Superseded `noaa_flare_catalog.csv`-dependent reports archived to `results/legacy/`; active docs, API (`ml/eval_results/current_evaluation_summary.json`), and `docs/MODEL_PROVENANCE.md` reconciled with official disk data (`3 C, 1 M, 0 X` overlaps; deterministic causal nowcasting primary; exploratory neural classifier honest caveats; no Fermi data in repo).

## Remaining Phases
- Phase 4: Local forecast backtest (`ml/backtest_forecast.py`) on `SoLEXS_dataset.parquet`.
- Phase 5: Frontend visualization & UX upgrades (`ForecastPanel.jsx`, replay flare-jump shortcut, Overview engine comparison, graceful API retry).
- Phase 6: Consolidated `pytest` coverage (nowcasting, replay, forecast validation edge cases), stray script cleanup, and full end-to-end smoke test.

## Guardrails
- Never modify raw FITS/parquet/catalog files (`data/raw/`, `data/official/`).
- Never delete model/data artifacts; archive legacy reports under `results/legacy/`.
- Never claim synthetic, unverified, or absent-dataset metrics.
