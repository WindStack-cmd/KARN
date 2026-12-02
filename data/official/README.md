# Official NOAA/NCEI GOES Flare Reports

This directory holds official NOAA/NCEI multi-satellite Level-2 Science GOES XRS flare report CSVs (`xrsf-l2-flrpt_science`):

1. **`noaa_ncei_goes_flare_report_2026.csv`**
   - Pre-existing authoritative 2026 GOES flare report used by `ml/create_labels.py` and `ml/audit_real_data_availability.py`.

2. **`noaa_ncei_goes_flare_report_2025.csv`**
   - **Source URL:** `https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/multi/l2/data/xrsf-l2-flrpt_science/csv/sci_xrsf-l2-flrpt_geo_y2025_v1-0-1.csv`
   - **Retrieved UTC:** `2026-11-27T13:05:42Z`
   - **Size:** `626,822` bytes
   - **SHA256:** `055903293d624c73fd26f3f078f3fb2691b9612fb8bb08117ae3bda20ca770ac`
   - **Purpose:** Official ground-truth flare catalogue covering `2025-09-01` through `2025-10-03` for Phase 3b (25-day SoLEXS causal nowcaster evaluation) and Phase 4 (SoLEXS-to-GOES peak flux / class calibration).
