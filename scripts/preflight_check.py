"""One-command preflight verification for KARN submission/demo readiness."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from ml.main import app  # noqa: E402


def check(name: str, ok: bool, detail: str) -> bool:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return ok


def main() -> int:
    results: list[bool] = []

    # 1. Required model and artifact files exist
    required_files = [
        ROOT / "models" / "forecast" / "ridge_model.pkl",
        ROOT / "ml" / "checkpoints" / "karn_binary_flare_temporal_experiment.pt",
        ROOT / "data" / "processed" / "training_windows" / "scaler.npz",
        ROOT / "data" / "processed" / "nowcasting" / "nowcasting_summary.json",
        ROOT / "results" / "forecast_backtest.json",
        ROOT / "results" / "experiments" / "current_reference.json",
        ROOT / "results" / "experiments" / "forecast_v2.json",
        ROOT / "results" / "experiments" / "onset_forecast.json",
        ROOT / "results" / "experiments" / "onset_circularity_audit.json",
        ROOT / "results" / "experiments" / "nowcast_event_eval.json",
        ROOT / "results" / "experiments" / "solexs_goes_calibration.json",
        ROOT / "results" / "experiments" / "comparison_current_vs_after.md",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required_files if not p.exists()]
    results.append(check("Model & data artifacts", not missing, "all present" if not missing else f"missing {missing}"))

    # 2. Frontend production build exists
    dist_index = ROOT / "frontend" / "dist" / "index.html"
    results.append(check("Frontend build (dist/index.html)", dist_index.exists(), str(dist_index.relative_to(ROOT))))

    # 3. API endpoints & Ridge sanity check
    client = TestClient(app)

    fs = client.get("/api/forecast/status")
    results.append(check("GET /api/forecast/status", fs.status_code == 200 and fs.json().get("model_available") is True, f"status={fs.status_code}"))

    fo = client.get("/api/forecast/observations")
    obs = fo.json().get("observations", []) if fo.status_code == 200 else []
    results.append(check("GET /api/forecast/observations", fo.status_code == 200 and len(obs) == 600, f"status={fo.status_code}, rows={len(obs)}"))

    fo_flare = client.get("/api/forecast/observations?window=flare")
    results.append(check("GET /api/forecast/observations?window=flare", fo_flare.status_code == 200 and len(fo_flare.json().get("observations", [])) == 600, f"status={fo_flare.status_code}"))

    if len(obs) == 600:
        mean_flux = sum(r["solexs_flux"] for r in obs) / 600.0
        fp = client.post("/api/forecast/prediction", json={"observations": obs})
        pred = fp.json().get("prediction") if fp.status_code == 200 else None
        sane = pred is not None and abs(pred - mean_flux) < 5.0 and pred > 5.0
        results.append(check("POST /api/forecast/prediction (sane range)", fp.status_code == 200 and sane, f"mean={mean_flux:.3f}, pred={pred}"))
    else:
        results.append(check("POST /api/forecast/prediction (sane range)", False, "missing 600 observations"))

    fb = client.get("/api/forecast/backtest")
    results.append(check("GET /api/forecast/backtest", fb.status_code == 200 and "solexs_parquet" in fb.json(), f"status={fb.status_code}"))

    rst = client.post("/api/nowcast/replay/reset?start_index=15629")
    adv = client.post("/api/nowcast/replay/advance?steps=985")
    client.post("/api/nowcast/replay/reset?start_index=0")
    helios_state = adv.json().get("helios", {}).get("state") if adv.status_code == 200 else None
    results.append(check("POST /api/nowcast/replay reset+advance", rst.status_code == 200 and adv.status_code == 200 and helios_state == "NOWCAST TRIGGERED", f"helios_state={helios_state}"))

    ev = client.get("/api/evaluation")
    results.append(check("GET /api/evaluation", ev.status_code == 200 and "official_usable_events" in ev.json(), f"status={ev.status_code}"))

    exp = client.get("/api/experiments/summary")
    exp_ok = exp.status_code == 200 and exp.json().get("experimental") is True and all(
        v.get("available") is True for v in exp.json().get("artifacts", {}).values()
    )
    results.append(check("GET /api/experiments/summary", exp_ok, f"status={exp.status_code}"))

    # 4. Pytest suite
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    last_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr.strip()
    results.append(check("pytest -q", proc.returncode == 0, last_line))

    passed = sum(results)
    print(f"\nPreflight summary: {passed}/{len(results)} checks PASSED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
