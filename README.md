# Near-Surface Soil Moisture Retrieval Using GNSS-IR

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GNSS-IR](https://img.shields.io/badge/Method-GNSS--IR-green.svg)](https://gnssrefl.readthedocs.io/)

## Overview

This repository implements a **GNSS Interferometric Reflectometry (GNSS-IR)** pipeline for estimating **near-surface soil moisture** from ground-based GNSS signal-to-noise ratio (SNR) data. The methodology exploits interference patterns between the direct GNSS signal and the surface-reflected signal recorded at geodetic-grade receivers, enabling continuous, low-cost, and all-weather soil moisture monitoring without any dedicated radiometric instrumentation.

### Methodology

1. **SNR Data Acquisition** — Raw RINEX observation files are downloaded or pre-processed from the field station.
2. **Arc Extraction** — Satellite rising/setting arcs with elevation angles between 5° and 25° are identified per azimuth sector.
3. **Lomb-Scargle Periodogram (LSP) Analysis** — Each SNR arc is detrended and transformed to the sine-of-elevation domain; dominant reflector heights (RH) are resolved via LSP.
4. **Reflector Height Inversion** — Temporal variations in RH are mapped to volumetric soil moisture (VSM) using a physics-informed empirical transfer function calibrated against in-situ sensors.
5. **Output Generation** — Results are aggregated into CF-compliant NetCDF files, tabular CSV summaries, and diagnostic plots.

This pipeline leverages the [`gnssrefl`](https://gnssrefl.readthedocs.io/) open-source toolkit and follows conventions established in:

> Larson, K. M., Small, E. E., Gutmann, E., Bilich, A., Braun, J., & Zavorotny, V. (2008). Use of GPS receivers as a soil moisture network for water cycle studies. *Geophysical Research Letters*, 35(24).

---

## Repository Structure

```
GNSS_SM/
│
├── gnssir_pipeline.py          # Main pipeline script
├── README.md                   # Project documentation (this file)
├── requirements.txt            # Python dependencies
├── .gitignore                  # Files and directories excluded from version control
│
├── dataset/                    # ⚠️  NOT tracked by Git (see .gitignore)
│   ├── rinex/                  # Raw RINEX observation files (.obs / .rnx)
│   ├── nav/                    # Navigation/broadcast ephemeris files
│   └── insitu/                 # In-situ soil moisture reference measurements
│
├── refl_code/                  # ⚠️  NOT tracked by Git — gnssrefl working directory
│   ├── input/
│   ├── orbits/
│   └── results/
│
└── output/                     # ⚠️  NOT tracked by Git — generated artefacts
    ├── netcdf/                 # soil_moisture_<site>_<year>.nc
    ├── csv/                    # soil_moisture_<site>_<year>.csv
    └── plots/                  # Diagnostic and summary figures (PNG/PDF)
```

> **Important:** The `dataset/`, `refl_code/`, and `output/` directories are excluded from version control via `.gitignore` because they may contain large binary files. Download or generate them locally by following the usage instructions below.

---

## Prerequisites

| Software | Minimum Version |
|----------|----------------|
| Python   | 3.8            |
| pip      | 21.0           |
| git      | 2.30           |

A working internet connection is required to download GNSS orbits and broadcast ephemeris files during the first run.

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/geethikamanam16-hue/gnss-ir-soil-moisture.git
cd gnss-ir-soil-moisture
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# Activate on Linux / macOS
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the GNSS-refl Environment Variable

`gnssrefl` requires the `REFL_CODE` environment variable to point to its working directory:

```bash
# Linux / macOS
export REFL_CODE=/path/to/your/refl_code

# Windows (PowerShell)
$Env:REFL_CODE = "C:\path\to\your\refl_code"
```

---

## Usage

### Run the Full Pipeline

```bash
python gnssir_pipeline.py
```

The pipeline will automatically:
1. Parse and validate RINEX files from `dataset/rinex/`
2. Compute SNR arcs and extract reflector heights via LSP analysis
3. Calibrate RH time-series to volumetric soil moisture
4. Export results to the `output/` directory

### Command-Line Options (if supported by your pipeline script)

```bash
python gnssir_pipeline.py --site P101 --year 2023 --doy-start 1 --doy-end 365
```

| Argument | Description | Default |
|----------|-------------|---------|
| `--site` | 4-character GNSS site ID | `P101` |
| `--year` | Processing year | Current year |
| `--doy-start` | Start day-of-year | `1` |
| `--doy-end` | End day-of-year | `365` |
| `--elevation-min` | Minimum elevation angle (°) | `5` |
| `--elevation-max` | Maximum elevation angle (°) | `25` |

---

## Generated Outputs

All outputs are written to the `output/` directory (excluded from version control).

### 1. NetCDF (Climate & Forecast Compliant)

**Path:** `output/netcdf/soil_moisture_<site>_<year>.nc`

| Variable | Units | Description |
|----------|-------|-------------|
| `time` | days since epoch | UTC timestamp |
| `reflector_height` | metres | Estimated RH from LSP peak |
| `soil_moisture` | m³/m³ | Volumetric soil moisture content |
| `amplitude` | — | LSP peak amplitude (quality proxy) |
| `peak2noise` | — | Peak-to-noise ratio (quality flag) |

### 2. CSV Summary

**Path:** `output/csv/soil_moisture_<site>_<year>.csv`

Comma-separated tabular export of the NetCDF variables, suitable for import into Excel, R, or MATLAB.

### 3. Diagnostic Plots

**Path:** `output/plots/`

| File | Description |
|------|-------------|
| `snr_arc_<doy>.png` | Raw SNR arcs with detrended overlay |
| `lsp_periodogram_<doy>.png` | LSP spectrum with peak annotation |
| `reflector_height_timeseries.png` | Daily RH time-series |
| `soil_moisture_timeseries.png` | Final SM retrieval vs. in-situ (if available) |
| `validation_scatter.png` | Scatter plot: GNSS-IR SM vs. gravimetric/TDR reference |

---

## Scientific References

- Larson, K. M. et al. (2008). Use of GPS receivers as a soil moisture network for water cycle studies. *GRL*, 35, L24405.
- Small, E. E., Larson, K. M., & Braun, J. J. (2010). Sensing vegetation growth with reflected GPS signals. *GRL*, 37, L12401.
- Chew, C. C., Small, E. E., Larson, K. M., & Zavorotny, V. U. (2014). Effects of near‐surface soil moisture on GPS SNR data. *IEEE TGRS*, 52(10), 6244–6256.
- Nievinski, F. G., & Larson, K. M. (2014). Forward modeling of GPS multipath for near-surface reflectometry and positioning applications. *GPS Solutions*, 18(2), 309–322.

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## Contact

For questions or collaboration inquiries, please open a GitHub Issue or contact the repository maintainer.
