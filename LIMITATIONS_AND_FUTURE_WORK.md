# Limitations and Future Work

## Current Limitations

- **Limited paired observation coverage:** Only two paired Aditya-L1 SoLEXS+HEL1OS observation days (`2026-07-30` and `2026-08-01`, `86,378` rows) are present, overlapping `3` C-class, `1` M-class, and `0` X-class official NOAA/NCEI events.
- **No validation flare examples:** The chronological validation split contains `0` flare examples, blocking valid threshold calibration for the exploratory neural classifier.
- **High false-positive burden in exploratory classifier:** Archived legacy evaluation showed `22,097` false-positive Quiet windows (`0.039177` precision) on `42,257` Quiet test windows.
- **Zero `BOTH` associations in current paired sample:** SoLEXS (`3` events) and HEL1OS (`13` events) did not independently trigger within 300s in the two available paired days.
- **Colab Ridge training provenance:** Raw `2026-05-08..10` training data and notebook are not in the repository (`docs/MODEL_PROVENANCE.md`), and loading `ridge_model.pkl` (`1.6.1`) under `scikit-learn 1.9.0` emits a benign `InconsistentVersionWarning`.
- **Absent external datasets:** Fermi data is not present anywhere in the repository; legacy GOES/DONKI scripts (`ml/karn_lstm_v2.pth`, `dataset_v2.py` which synthesizes flux where GOES is missing) are legacy, have no saved metrics, and are not used by the active API.
- **Research-only status:** Neither nowcasting nor forecasting outputs constitute an operational space-weather warning system.

## Future Work

1. Acquire additional independent paired SoLEXS+HEL1OS Level-1 FITS periods from PRADAN/ISSDC covering Quiet, C, M, and X activity across multiple dates.
2. Rebuild supervised training/validation/test windows directly from `aditya_labels.csv` once multi-date paired M/X coverage is available.
3. Calibrate classifier probability thresholds strictly on a flare-positive validation set and evaluate event-level precision/recall.
4. Re-train and benchmark forecasting models (Persistence, Ridge, tree/sequence models) inside a unified, locally reproducible chronological pipeline.
