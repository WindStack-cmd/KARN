# Ridge Colab Reproduction (`2026-05-08..10`)

Evaluated strictly contiguous finite `600s -> t+120s` SoLEXS `COUNTS` windows from `C:\Users\DELL\Downloads\AL1_SLX_L1_20260508..10_v1.0.zip` (train: `05-08` + `05-09` = `126,715` windows; test: `05-10` = `84,960` windows). `models/forecast/ridge_model.pkl` was **not** modified.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence (reproduced `05-10`) | 15.4033 | 75.3832 | 0.9673 |
| Fresh Ridge (`alpha=1.0`, `05-08..09` -> `05-10`) | 12.9599 | 65.5398 | 0.9753 |
| Frozen Handoff Ridge (`ridge_model.pkl` on `05-10`) | 12.9597 | 65.5434 | 0.9753 |
| Colab `metadata.json` Persistence (inherited) | 15.3870 | 75.3311 | 0.9673 |
| Colab `metadata.json` Ridge (inherited) | 12.9455 | 65.4980 | 0.9753 |

- **Fresh Ridge parameters:** `coef_sum=0.893146`, `intercept=1.587568`
- **Frozen Ridge parameters:** `coef_sum=0.893147`, `intercept=1.587045`
