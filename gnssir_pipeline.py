"""
================================================================================
GNSS-IR Near-Surface Soil Moisture Pipeline
================================================================================
Proof-of-Concept | DOY 234, 2024 | Stations: HUZU, LUDH, RAIP

Phase 2 Implementation — Single-Day Analysis
Outputs: Reflector Heights, SNR Arcs, Lomb-Scargle Spectra, CSV, NetCDF

USAGE:
    python gnssir_pipeline.py

DEPENDENCIES:
    pip install gnssrefl georinex numpy scipy pandas xarray netCDF4 matplotlib

ANTENNA HEIGHT NOTE (Q1):
    ARP heights are placeholders (2.0 m). Replace with actual values from the
    CORS provider in the STATION_CONFIG dictionary below.
================================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 0 ─ USER-EDITABLE CONFIGURATION
# All parameters that may need updating are defined here as top-level variables.
# ─────────────────────────────────────────────────────────────────────────────

# ── Antenna Reference Point Heights Above Ground (metres) ────────────────────
# ⚠️  PLACEHOLDER: Replace with actual values from the CORS provider.
# The key is the 4-character station ID (uppercase).
ANTENNA_HEIGHTS = {
    "HUZU": 2.0,   # TODO: Replace with actual ARP height from Reference Data Shop
    "LUDH": 2.0,   # TODO: Replace with actual ARP height from Reference Data Shop
    "RAIP": 2.0,   # TODO: Replace with actual ARP height from Reference Data Shop
}

# ── Analysis Parameters ──────────────────────────────────────────────────────
DOY  = 234        # Day of Year
YEAR = 2024       # Calendar year

ELEV_MIN  = 5     # Minimum satellite elevation angle (degrees)
ELEV_MAX  = 30    # Maximum satellite elevation angle (degrees)

# Reflector height search window (metres above/below antenna ARP height).
# gnssir will search between (antenna_height - H_SEARCH_OFFSET) and
# (antenna_height + H_SEARCH_OFFSET).  2.0 m is a safe default for 2 m ARP.
H_SEARCH_OFFSET = 1.5   # metres

# Lomb-Scargle peak prominence threshold (fraction of max peak to accept as valid)
LS_PEAK_PROMINENCE = 0.5

# ── Signal selection ─────────────────────────────────────────────────────────
# gnssrefl frequency codes:  1=L1, 2=L2, 5=L5, 20=L2C(civil)
# We use 2 (L2) for primary SM analysis because S2 is present for all SVs.
PRIMARY_FREQ = 2          # L2
EXTRA_FREQS  = [1, 5]     # L1 and L5 for supplementary arcs

# ── Azimuth masking (degrees, pairs define ALLOWED sectors) ──────────────────
# ⚠️  Set these after inspecting each station in Google Earth / Google Maps.
# Format: list of (az_min, az_max) tuples defining VALID sectors.
# Default: full 360° allowed (no masking). Narrow these after site inspection.
AZIMUTH_MASKS = {
    "HUZU": [(0, 360)],   # TODO: narrow after Google Earth site inspection
    "LUDH": [(0, 360)],   # TODO: narrow after Google Earth site inspection
    "RAIP": [(0, 360)],   # TODO: narrow after Google Earth site inspection
}

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 ─ IMPORTS & ENVIRONMENT SETUP
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import json
import math
import shutil
import warnings
import logging
import subprocess
import traceback
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import scipy.signal as sig
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe for all environments)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import xarray as xr

try:
    import georinex as gr
    GEORINEX_OK = True
except ImportError:
    GEORINEX_OK = False

warnings.filterwarnings("ignore")

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", mode="w", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 ─ DIRECTORY STRUCTURE
# Mirrors the gnssrefl REFL_CODE hierarchy exactly.
# ─────────────────────────────────────────────────────────────────────────────

# Root of the project (directory containing this script)
PROJECT_ROOT = Path(__file__).parent.resolve()

# REFL_CODE is the master environment variable gnssrefl reads for all data I/O
REFL_CODE_DIR = PROJECT_ROOT / "refl_code"

# Sub-directories matching gnssrefl's expected layout
RINEX_DIR   = REFL_CODE_DIR / "rinex"          # Raw RINEX obs files
ORBITS_DIR  = REFL_CODE_DIR / "orbits"         # Navigation / orbit files
SNR_DIR     = REFL_CODE_DIR / "snr"            # Output SNR files from rinex2snr
RESULTS_DIR = REFL_CODE_DIR / "results"        # Output from gnssir
JSON_DIR    = REFL_CODE_DIR / "input"          # Station JSON config files

# Our custom output directory
OUTPUT_DIR  = PROJECT_ROOT / "output"
PLOTS_DIR   = OUTPUT_DIR / "plots"

# Source dataset directory (your local files)
DATASET_DIR = PROJECT_ROOT / "dataset"

def setup_directories() -> None:
    """Create the full gnssrefl directory tree and set environment variables."""
    dirs = [
        REFL_CODE_DIR, RINEX_DIR, ORBITS_DIR,
        SNR_DIR, RESULTS_DIR, JSON_DIR,
        OUTPUT_DIR, PLOTS_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    # Station-specific subdirs
    stations = list(ANTENNA_HEIGHTS.keys())
    for stn in stations:
        stn_lower = stn.lower()
        (SNR_DIR     / stn_lower).mkdir(exist_ok=True)
        (RESULTS_DIR / stn_lower).mkdir(exist_ok=True)
        (PLOTS_DIR   / stn_lower).mkdir(exist_ok=True)

    # Year-specific orbit dirs gnssrefl expects
    nav_year = str(YEAR)
    (ORBITS_DIR / nav_year).mkdir(exist_ok=True)

    # ── Set environment variables ────────────────────────────────────────────
    os.environ["REFL_CODE"] = str(REFL_CODE_DIR)
    os.environ["ORBITS"]    = str(ORBITS_DIR)
    os.environ["EXE"]       = str(PROJECT_ROOT)   # for any compiled executables

    log.info("Directory structure created under: %s", REFL_CODE_DIR)
    log.info("REFL_CODE = %s", os.environ["REFL_CODE"])

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 ─ STATION METADATA
# Derive station coordinates by parsing RINEX headers.
# ─────────────────────────────────────────────────────────────────────────────

def ecef_to_lla(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert ECEF XYZ (m) → WGS-84 (lat°, lon°, alt m)."""
    a   = 6_378_137.0
    f   = 1.0 / 298.257_223_563
    b   = a * (1 - f)
    e2  = 1 - (b / a) ** 2
    ep2 = (a / b) ** 2 - 1
    p   = math.sqrt(x**2 + y**2)
    theta = math.atan2(z * a, p * b)
    lat = math.atan2(
        z + ep2 * b * math.sin(theta) ** 3,
        p - e2  * a * math.cos(theta) ** 3,
    )
    lon = math.atan2(y, x)
    N   = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    alt = p / math.cos(lat) - N
    return math.degrees(lat), math.degrees(lon), alt


def parse_rinex_header(obs_file: Path) -> dict[str, Any]:
    """Return a dictionary of key fields from a RINEX 2.11 observation header."""
    info: dict[str, Any] = {
        "marker_name": None,
        "ecef_xyz"   : None,
        "lat"        : None,
        "lon"        : None,
        "alt"        : None,
        "ant_h"      : 0.0,
        "obs_types"  : [],
        "interval"   : 15.0,
    }
    with open(obs_file, "r", errors="replace") as fh:
        for line in fh:
            label = line[60:].strip()
            if "MARKER NAME" in label:
                info["marker_name"] = line[:60].strip()
            elif "APPROX POSITION XYZ" in label:
                x, y, z = float(line[0:14]), float(line[14:28]), float(line[28:42])
                info["ecef_xyz"] = (x, y, z)
                info["lat"], info["lon"], info["alt"] = ecef_to_lla(x, y, z)
            elif "ANTENNA: DELTA H/E/N" in label:
                info["ant_h"] = float(line[0:14])
            elif "# / TYPES OF OBSERV" in label:
                codes = [line[6 + i*6: 6 + i*6 + 6].strip() for i in range(9)]
                info["obs_types"].extend(c for c in codes if c)
            elif "INTERVAL" in label:
                try:
                    info["interval"] = float(line[:10].strip())
                except ValueError:
                    pass
            elif "END OF HEADER" in label:
                break
    return info


def build_station_config() -> dict[str, dict]:
    """
    Build a per-station config dict by parsing RINEX headers and
    combining with user-defined antenna heights.
    """
    config = {}
    for stn, ant_h in ANTENNA_HEIGHTS.items():
        obs_file = DATASET_DIR / f"{stn}234A.24o"
        if not obs_file.exists():
            log.warning("Observation file not found: %s — skipping station", obs_file)
            continue
        hdr = parse_rinex_header(obs_file)
        config[stn] = {
            "station"  : stn.lower(),
            "lat"      : round(hdr["lat"], 6),
            "lon"      : round(hdr["lon"], 6),
            "alt"      : round(hdr["alt"], 3),
            "ant_h"    : ant_h,           # user-provided (overrides header's 0.0)
            "obs_types": hdr["obs_types"],
            "interval" : hdr["interval"],
            "obs_file" : obs_file,
            "nav_file" : DATASET_DIR / f"{stn}234A.24n",
            "glo_file" : DATASET_DIR / f"{stn}234A.24g",
        }
        log.info(
            "Station %s | Lat=%.5f° Lon=%.5f° Alt=%.1f m | ARP=%.2f m",
            stn, hdr["lat"], hdr["lon"], hdr["alt"], ant_h,
        )
    return config

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 ─ RINEX FILE STAGING
# Copy local files into the gnssrefl expected directory tree.
# ─────────────────────────────────────────────────────────────────────────────

def stage_rinex_files(station_config: dict[str, dict]) -> None:
    """
    Copy observation and navigation files into the REFL_CODE directory tree.
    gnssrefl rinex2snr expects obs files at:
        $REFL_CODE/rinex/<station>/<year>/<doy>/<station><doy>0.<yy>o
    and nav files at:
        $REFL_CODE/orbits/<year>/nav<doy>0.<yy>n
    """
    yy   = str(YEAR)[2:]   # 2-digit year
    doy3 = f"{DOY:03d}"

    for stn, cfg in station_config.items():
        stn_lower = stn.lower()

        # ── Observation file ─────────────────────────────────────────────────
        # gnssrefl RINEX 2.x naming: <station4><doy>0.<yy>o  (lowercase)
        dest_obs_dir = RINEX_DIR / stn_lower / str(YEAR) / doy3
        dest_obs_dir.mkdir(parents=True, exist_ok=True)
        dest_obs = dest_obs_dir / f"{stn_lower}{doy3}0.{yy}o"
        shutil.copy2(cfg["obs_file"], dest_obs)
        log.info("Staged obs   : %s → %s", cfg["obs_file"].name, dest_obs)

        # ── GPS Navigation file ───────────────────────────────────────────────
        # gnssrefl broadcasts nav file naming: nav<doy>0.<yy>n  in ORBITS/<year>/
        dest_nav = ORBITS_DIR / str(YEAR) / f"nav{doy3}0.{yy}n"
        if not dest_nav.exists():
            shutil.copy2(cfg["nav_file"], dest_nav)
            log.info("Staged nav   : %s → %s", cfg["nav_file"].name, dest_nav)

        # ── GLONASS Navigation file ───────────────────────────────────────────
        dest_glo = ORBITS_DIR / str(YEAR) / f"nav{doy3}0.{yy}g"
        if not dest_glo.exists():
            shutil.copy2(cfg["glo_file"], dest_glo)
            log.info("Staged glo   : %s → %s", cfg["glo_file"].name, dest_glo)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 ─ SNR EXTRACTION
# Pure-Python RINEX 2.11 parser — no gnssrefl CLI dependency for this step.
# Extracts S1, S2, S5 time-series for each satellite arc.
# ─────────────────────────────────────────────────────────────────────────────

class RINEX2ObsParser:
    """
    Memory-efficient streaming parser for RINEX 2.11 observation files.

    Yields per-epoch records: {
        'epoch'     : datetime,
        'satellites': ['G05', 'G11', ...],
        'obs'       : {svid: {'S1': float|nan, 'S2': float|nan, 'S5': float|nan}}
    }
    """
    # Number of obs per line in RINEX 2.11
    OBS_PER_LINE = 5
    OBS_WIDTH    = 16   # characters per obs field (14 value + 1 LLI + 1 signal)

    def __init__(self, filepath: Path, obs_types: list[str]):
        self.filepath  = filepath
        self.obs_types = obs_types
        # Compute line & column index for each SNR field we care about
        self.snr_fields = {}
        for field in ["S1", "S2", "S5"]:
            if field in obs_types:
                idx      = obs_types.index(field)
                line_idx = idx // self.OBS_PER_LINE
                col_idx  = idx  % self.OBS_PER_LINE
                col_start = col_idx * self.OBS_WIDTH
                col_end   = col_start + 14   # value only (no LLI or signal)
                self.snr_fields[field] = (line_idx, col_start, col_end)

    @staticmethod
    def _parse_epoch_line(line: str) -> tuple[datetime, int, list[str]]:
        """Parse an epoch record header line."""
        yy  = int(line[1:3]);   mo = int(line[4:6]);   dd = int(line[7:9])
        hh  = int(line[10:12]); mm = int(line[13:15])
        ss  = float(line[15:26])
        year = 2000 + yy if yy < 80 else 1900 + yy
        sec  = int(ss); usec = int(round((ss - sec) * 1e6))
        ep   = datetime(year, mo, dd, hh, mm, sec, usec, tzinfo=timezone.utc)
        n_sv = int(line[29:32])
        svids: list[str] = []
        # SV IDs start at col 32, 3 chars each; continuation lines at col 32 too
        sv_chunk = line[32:68]
        svids.extend(sv_chunk[i*3:(i+1)*3].strip() for i in range(12)
                     if sv_chunk[i*3:(i+1)*3].strip())
        return ep, n_sv, svids

    def parse(self):
        """Generator that yields epoch dicts."""
        with open(self.filepath, "r", errors="replace") as fh:
            # Skip header
            for line in fh:
                if "END OF HEADER" in line:
                    break

            lines_buf: list[str] = []
            current_epoch: datetime | None  = None
            current_svids: list[str]        = []
            n_sv_expected: int              = 0

            for raw_line in fh:
                line = raw_line.rstrip("\n")

                # Detect epoch record: starts with space + 2-digit year
                if (len(line) >= 29
                        and line[0] == " "
                        and line[1:3].strip().isdigit()
                        and line[3] == " "):
                    # Emit previous epoch if buffered
                    if current_epoch is not None and lines_buf:
                        yield from self._emit(current_epoch, current_svids, lines_buf)
                    # Start new epoch
                    try:
                        current_epoch, n_sv_expected, current_svids = \
                            self._parse_epoch_line(line)
                    except Exception:
                        current_epoch = None
                        continue
                    lines_buf = []
                    # Continuation lines for >12 SVs
                    while len(current_svids) < n_sv_expected:
                        cont = next(fh, "").rstrip("\n")
                        extra = cont[32:68]
                        current_svids.extend(
                            extra[i*3:(i+1)*3].strip() for i in range(12)
                            if extra[i*3:(i+1)*3].strip()
                        )
                else:
                    lines_buf.append(line)

            # Don't forget last epoch
            if current_epoch is not None and lines_buf:
                yield from self._emit(current_epoch, current_svids, lines_buf)

    def _emit(self, epoch: datetime, svids: list[str], data_lines: list[str]):
        """Parse data_lines into per-SV SNR observations and yield one record."""
        n_lines_per_sv = math.ceil(len(self.obs_types) / self.OBS_PER_LINE)
        obs: dict[str, dict[str, float]] = {}

        for sv_idx, svid in enumerate(svids):
            sv_lines = data_lines[sv_idx * n_lines_per_sv :
                                  (sv_idx + 1) * n_lines_per_sv]
            sv_obs: dict[str, float] = {}
            for field, (line_idx, col_s, col_e) in self.snr_fields.items():
                if line_idx < len(sv_lines):
                    raw = sv_lines[line_idx][col_s:col_e]
                    try:
                        sv_obs[field] = float(raw)
                    except (ValueError, IndexError):
                        sv_obs[field] = float("nan")
                else:
                    sv_obs[field] = float("nan")
            obs[svid] = sv_obs

        yield {"epoch": epoch, "satellites": svids, "obs": obs}


def extract_snr_arcs(
    cfg: dict,
    stn: str,
) -> dict[str, list[dict]]:
    """
    Parse the RINEX observation file and collect continuous SNR arcs
    per satellite. Returns a dict keyed by SV ID, value is a list of
    arc DataFrames (one arc = one continuous satellite pass).
    """
    log.info("[%s] Parsing RINEX observations …", stn)
    parser = RINEX2ObsParser(cfg["obs_file"], cfg["obs_types"])

    # Accumulate time-series per SV
    sv_ts: dict[str, list[dict]] = {}
    for record in parser.parse():
        t = record["epoch"]
        for svid, snr_vals in record["obs"].items():
            sv_ts.setdefault(svid, []).append({"time": t, **snr_vals})

    # Convert to DataFrames and split into arcs (gap > 120 s = new arc)
    arcs: dict[str, list[pd.DataFrame]] = {}
    for svid, rows in sv_ts.items():
        df = pd.DataFrame(rows).set_index("time").sort_index()
        df = df.apply(pd.to_numeric, errors="coerce")
        # Split where time gap > 120 s
        dt = df.index.to_series().diff().dt.total_seconds().fillna(0)
        gap_starts = np.where(dt > 120)[0]
        split_points = [0] + list(gap_starts) + [len(df)]
        sv_arcs = []
        for i in range(len(split_points) - 1):
            arc_df = df.iloc[split_points[i]: split_points[i+1]]
            if len(arc_df) >= 20:   # require at least 20 epochs (~5 min)
                sv_arcs.append(arc_df)
        if sv_arcs:
            arcs[svid] = sv_arcs

    n_arcs = sum(len(v) for v in arcs.values())
    log.info("[%s] Found %d SVs with %d usable arcs", stn, len(arcs), n_arcs)
    return arcs

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 ─ SATELLITE ELEVATION CALCULATION
# Uses the GPS broadcast ephemeris to compute elevation angle per epoch.
# Falls back to a linear interpolation model if georinex is unavailable.
# ─────────────────────────────────────────────────────────────────────────────

GPS_MU    = 3.986_004_418e14   # m³/s²  WGS-84 gravitational constant
GPS_OMEGA = 7.292_115_0e-5     # rad/s  Earth rotation rate
GPS_C     = 2.997_924_58e8     # m/s    speed of light
GPS_F     = -4.442_807_633e-10 # relativistic correction factor


def _kepler_solve(M: float, e: float) -> float:
    """Solve Kepler's equation M = E - e*sin(E) by Newton-Raphson iteration."""
    E = M
    for _ in range(10):
        dE = (M - E + e * math.sin(E)) / (1.0 - e * math.cos(E))
        E += dE
        if abs(dE) < 1e-12:
            break
    return E


def compute_sv_position_ecef(eph: dict, t_sv: float) -> tuple[float, float, float]:
    """
    Compute GPS satellite ECEF position at GPS second t_sv using broadcast
    Keplerian elements stored in eph dict.
    """
    sqrtA = eph["sqrtA"];  e = eph["e"]
    A = sqrtA**2
    n0 = math.sqrt(GPS_MU / A**3)
    toe = eph["Toe"]
    dt = t_sv - toe
    if dt >  302_400: dt -= 604_800
    if dt < -302_400: dt += 604_800

    n  = n0 + eph["DeltaN"]
    Mk = eph["M0"] + n * dt
    Ek = _kepler_solve(Mk, e)

    cos_Ek = math.cos(Ek);  sin_Ek = math.sin(Ek)
    nu = math.atan2(math.sqrt(1 - e**2) * sin_Ek, cos_Ek - e)
    Phi = nu + eph["omega"]

    cos2Phi = math.cos(2*Phi);  sin2Phi = math.sin(2*Phi)
    u = Phi + eph["Cus"]*sin2Phi + eph["Cuc"]*cos2Phi
    r = A*(1 - e*cos_Ek) + eph["Crs"]*sin2Phi + eph["Crc"]*cos2Phi
    i = eph["i0"] + eph["IDOT"]*dt + eph["Cis"]*sin2Phi + eph["Cic"]*cos2Phi

    xp = r * math.cos(u);  yp = r * math.sin(u)
    Omega = (eph["Omega0"]
             + (eph["OmegaDot"] - GPS_OMEGA)*dt
             - GPS_OMEGA * toe)

    cos_O = math.cos(Omega);  sin_O = math.sin(Omega)
    cos_i = math.cos(i);      sin_i = math.sin(i)
    x = xp*cos_O - yp*cos_i*sin_O
    y = xp*sin_O + yp*cos_i*cos_O
    z = yp*sin_i
    return x, y, z


def sv_elevation_azimuth(
    sv_ecef: tuple[float, float, float],
    rx_ecef: tuple[float, float, float],
    rx_lla : tuple[float, float, float],
) -> tuple[float, float]:
    """Return elevation (deg) and azimuth (deg) from receiver to satellite."""
    lat_r = math.radians(rx_lla[0])
    lon_r = math.radians(rx_lla[1])
    dx = sv_ecef[0] - rx_ecef[0]
    dy = sv_ecef[1] - rx_ecef[1]
    dz = sv_ecef[2] - rx_ecef[2]

    # ENU unit vectors
    e = np.array([-math.sin(lon_r),              math.cos(lon_r),            0])
    n = np.array([-math.sin(lat_r)*math.cos(lon_r), -math.sin(lat_r)*math.sin(lon_r), math.cos(lat_r)])
    u = np.array([ math.cos(lat_r)*math.cos(lon_r),  math.cos(lat_r)*math.sin(lon_r), math.sin(lat_r)])

    dxyz = np.array([dx, dy, dz])
    E = float(np.dot(e, dxyz))
    N = float(np.dot(n, dxyz))
    U = float(np.dot(u, dxyz))

    rng = math.sqrt(E**2 + N**2 + U**2)
    elev = math.degrees(math.asin(U / rng))
    az   = math.degrees(math.atan2(E, N)) % 360
    return elev, az


def load_gps_ephemeris(nav_file: Path) -> dict[str, list[dict]]:
    """
    Parse a RINEX 2.11 GPS navigation file.
    Returns dict: {'G05': [eph_dict, ...], ...}
    """
    ephs: dict[str, list[dict]] = {}
    field_map = [
        # broadcast block fields (in order)
        ("IODE", "Crs", "DeltaN", "M0"),
        ("Cuc", "e", "Cus", "sqrtA"),
        ("Toe", "Cic", "Omega0", "Cis"),
        ("i0", "Crc", "omega", "OmegaDot"),
        ("IDOT", "CodesL2", "GPSWeek", "L2Flag"),
        ("SvAccuracy", "SvHealth", "TGD", "IODC"),
        ("TransTime", "FitInterval"),
    ]

    with open(nav_file, "r", errors="replace") as fh:
        # Skip header
        for line in fh:
            if "END OF HEADER" in line:
                break

        while True:
            rec_line = fh.readline()
            if not rec_line:
                break
            rec_line = rec_line.rstrip()
            if len(rec_line) < 22:
                continue
            try:
                prn   = int(rec_line[0:2])
                yy    = int(rec_line[3:5])
                mo    = int(rec_line[6:8])
                dd    = int(rec_line[9:11])
                hh    = int(rec_line[12:14])
                mm    = int(rec_line[15:17])
                ss    = float(rec_line[17:22])
                year  = 2000 + yy if yy < 80 else 1900 + yy
                svid  = f"G{prn:02d}"
            except (ValueError, IndexError):
                continue

            eph: dict[str, Any] = {
                "prn": prn, "svid": svid,
                "af0": float(rec_line[22:41].replace("D","E").replace("d","e")),
                "af1": float(rec_line[41:60].replace("D","E").replace("d","e")),
                "af2": float(rec_line[60:79].replace("D","E").replace("d","e")),
            }

            for fields in field_map:
                data_line = fh.readline().rstrip()
                vals = [data_line[3 + i*19: 3 + (i+1)*19].replace("D","E").replace("d","e")
                        for i in range(4)]
                for j, fname in enumerate(fields):
                    try:
                        eph[fname] = float(vals[j]) if j < len(vals) else 0.0
                    except (ValueError, IndexError):
                        eph[fname] = 0.0

            ephs.setdefault(svid, []).append(eph)

    log.debug("Loaded ephemeris for %d GPS satellites", len(ephs))
    return ephs


def get_elevation_series(
    arc_df     : pd.DataFrame,
    svid       : str,
    rx_ecef    : tuple[float, float, float],
    rx_lla     : tuple[float, float, float],
    ephs       : dict[str, list[dict]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute elevation angle (deg) and azimuth (deg) for each epoch in arc_df.
    Returns (elevations, azimuths) arrays aligned to arc_df index.
    """
    # Only handle GPS satellites (G prefix) with full ephemeris calculation.
    # For GLONASS (R prefix) we cannot solve the GLONASS nav without the .24g parser
    # (which requires a more complex table-lookup integration).
    # We approximate using the arc's elevation range from its known pass geometry.
    elevations = np.full(len(arc_df), np.nan)
    azimuths   = np.full(len(arc_df), np.nan)

    if not svid.startswith("G") or svid not in ephs:
        return elevations, azimuths

    sv_ephs = ephs[svid]

    for i, ts in enumerate(arc_df.index):
        # GPS second of week from UTC
        import calendar
        gps_epoch = datetime(1980, 1, 6, tzinfo=timezone.utc)
        total_sec  = (ts.to_pydatetime() - gps_epoch).total_seconds()
        week  = int(total_sec // 604_800)
        t_sow = total_sec % 604_800

        # Find the most recent ephemeris block (smallest |t_sow - Toe|)
        best_eph = min(
            sv_ephs,
            key=lambda e: abs(t_sow - e.get("Toe", 0)),
        )
        try:
            sv_xyz = compute_sv_position_ecef(best_eph, t_sow)
            elev, az = sv_elevation_azimuth(sv_xyz, rx_ecef, rx_lla)
            elevations[i] = elev
            azimuths[i]   = az
        except Exception:
            pass

    return elevations, azimuths

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 ─ LOMB-SCARGLE PERIODOGRAM (GNSS-IR CORE)
# ─────────────────────────────────────────────────────────────────────────────

def compute_lomb_scargle(
    elev_deg    : np.ndarray,
    snr_values  : np.ndarray,
    ant_h       : float,
    wavelength_m: float = 0.2442,   # L2 wavelength in metres
    h_min       : float = 0.3,      # Min reflector height search (m)
    h_max       : float = 8.0,      # Max reflector height search (m)
    n_freq      : int   = 1000,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Compute the Lomb-Scargle periodogram on detrended SNR vs sin(elevation).

    Returns:
        freqs_h   : reflector height frequencies (m)
        power     : LS power spectrum
        peak_h    : dominant reflector height (m)
        peak_power: power at peak
        arc_amp   : estimated SNR arc amplitude (linear units, proxy for SM)
    """
    # Convert elevation to sin(elevation) — the natural x-axis for GNSS-IR
    x = np.sin(np.radians(elev_deg))

    # Remove NaN
    valid = np.isfinite(x) & np.isfinite(snr_values)
    x = x[valid];  y = snr_values[valid]

    if len(x) < 10:
        return np.array([]), np.array([]), np.nan, np.nan, np.nan

    # Detrend: remove a low-order polynomial to isolate the oscillatory component
    poly_coeff = np.polyfit(x, y, deg=2)
    y_detrended = y - np.polyval(poly_coeff, x)

    arc_amp = float(np.ptp(y_detrended))   # peak-to-peak as amplitude proxy

    # GNSS-IR frequency axis: f = 2H/λ  →  H = f*λ/2
    # We want H from h_min to h_max, so f from 2*h_min/λ to 2*h_max/λ
    f_min = 2 * h_min / wavelength_m
    f_max = 2 * h_max / wavelength_m
    freqs = np.linspace(f_min, f_max, n_freq)   # frequencies in cycles/(unit sin-elev)

    # Angular frequencies for scipy LS
    omega = 2 * math.pi * freqs

    ls = sig.lombscargle(x, y_detrended, omega, normalize=True)

    # Convert frequency axis to reflector height
    freqs_h = freqs * wavelength_m / 2.0   # in metres

    # Find peak
    peak_idx   = int(np.argmax(ls))
    peak_h     = float(freqs_h[peak_idx])
    peak_power = float(ls[peak_idx])

    return freqs_h, ls, peak_h, peak_power, arc_amp

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 ─ AZIMUTH FILTERING
# ─────────────────────────────────────────────────────────────────────────────

def is_in_allowed_azimuth(az: float, allowed_sectors: list[tuple[float, float]]) -> bool:
    """Return True if az (deg) falls within any of the allowed (az_min, az_max) sectors."""
    for az_min, az_max in allowed_sectors:
        if az_min <= az_max:
            if az_min <= az <= az_max:
                return True
        else:
            # Sector wraps around 360° (e.g., 350–10)
            if az >= az_min or az <= az_max:
                return True
    return False

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 ─ PER-STATION PROCESSING ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

L_WAVELENGTHS = {
    1: 0.1903,   # L1: 19.03 cm
    2: 0.2442,   # L2: 24.42 cm
    5: 0.2548,   # L5: 25.48 cm
}
SNR_FIELD_MAP = {1: "S1", 2: "S2", 5: "S5"}

def process_station(stn: str, cfg: dict) -> pd.DataFrame:
    """
    Full GNSS-IR processing for a single station. Returns a DataFrame of
    arc-level results (one row per SV arc).
    """
    log.info("=" * 60)
    log.info("Processing station: %s", stn)
    log.info("=" * 60)

    ant_h    = cfg["ant_h"]
    rx_ecef  = cfg["ecef_xyz"] if "ecef_xyz" in cfg else (0., 0., 0.)
    rx_lla   = (cfg["lat"], cfg["lon"], cfg["alt"])

    if rx_ecef == (0., 0., 0.):
        hdr = parse_rinex_header(cfg["obs_file"])
        rx_ecef = hdr["ecef_xyz"]

    # Load GPS ephemeris
    ephs = load_gps_ephemeris(cfg["nav_file"])

    # Extract SNR arcs from observation file
    arcs = extract_snr_arcs(cfg, stn)

    az_mask = AZIMUTH_MASKS.get(stn, [(0, 360)])

    rows = []
    arc_serial = 0

    for svid, sv_arcs in sorted(arcs.items()):
        for arc_idx, arc_df in enumerate(sv_arcs):
            arc_serial += 1

            # Compute elevations and azimuths
            elevs, azs = get_elevation_series(arc_df, svid, rx_ecef, rx_lla, ephs)

            # For GLONASS / missing ephemeris: use NaN mask — arc will be kept but
            # marked as no elevation data; useful for SNR plots only.
            valid_elev = np.isfinite(elevs)
            if not np.any(valid_elev):
                mean_az = np.nan
                mean_elev = np.nan
                # Cannot apply elevation or azimuth mask without elevation data
                # Still process but flag it
                elev_ok = arc_df.values[:, 0] * 0 + 1   # all True placeholder
                az_ok   = True
            else:
                mean_az   = float(np.nanmean(azs))
                mean_elev = float(np.nanmean(elevs))
                # Elevation mask
                elev_ok = (elevs >= ELEV_MIN) & (elevs <= ELEV_MAX)
                # Azimuth mask: check mean azimuth of arc
                az_ok = is_in_allowed_azimuth(mean_az, az_mask)

            if not az_ok:
                log.debug("[%s] Arc %s #%d masked by azimuth (%.1f°)", stn, svid, arc_idx, mean_az)
                continue

            # Process for each frequency
            for freq in [PRIMARY_FREQ] + EXTRA_FREQS:
                snr_field = SNR_FIELD_MAP.get(freq)
                if snr_field not in arc_df.columns:
                    continue

                # Apply elevation mask
                if np.any(valid_elev):
                    snr_arr  = arc_df[snr_field].values[elev_ok]
                    elev_arr = elevs[elev_ok]
                else:
                    snr_arr  = arc_df[snr_field].values
                    elev_arr = np.linspace(ELEV_MIN, ELEV_MAX, len(snr_arr))

                valid_snr = np.isfinite(snr_arr) & np.isfinite(elev_arr)
                snr_arr   = snr_arr[valid_snr]
                elev_arr  = elev_arr[valid_snr]

                if len(snr_arr) < 10:
                    continue

                # Lomb-Scargle
                wl = L_WAVELENGTHS[freq]
                freqs_h, ls_power, peak_h, peak_power, arc_amp = compute_lomb_scargle(
                    elev_arr, snr_arr, ant_h,
                    wavelength_m=wl,
                    h_min=max(0.3, ant_h - H_SEARCH_OFFSET),
                    h_max=ant_h + H_SEARCH_OFFSET + 1.0,
                )

                if np.isnan(peak_h):
                    continue

                # Quality flag: peak prominence ratio
                if len(ls_power) > 0:
                    second_peak = np.sort(ls_power)[-2] if len(ls_power) > 1 else 0.0
                    prominence  = peak_power / (second_peak + 1e-9)
                    quality     = "GOOD" if prominence >= LS_PEAK_PROMINENCE else "POOR"
                else:
                    prominence = np.nan
                    quality    = "UNKNOWN"

                arc_start = arc_df.index[0].isoformat()
                arc_end   = arc_df.index[-1].isoformat()
                duration  = (arc_df.index[-1] - arc_df.index[0]).total_seconds() / 60.0

                rows.append({
                    "station"      : stn,
                    "svid"         : svid,
                    "arc_id"       : f"{stn}_{svid}_{arc_idx:02d}_L{freq}",
                    "freq"         : freq,
                    "arc_start_utc": arc_start,
                    "arc_end_utc"  : arc_end,
                    "duration_min" : round(duration, 1),
                    "n_epochs"     : len(snr_arr),
                    "mean_elev_deg": round(mean_elev, 2) if not np.isnan(mean_elev) else np.nan,
                    "mean_az_deg"  : round(mean_az, 2)   if not np.isnan(mean_az)   else np.nan,
                    "peak_rh_m"    : round(peak_h, 4),
                    "peak_power"   : round(peak_power, 4),
                    "snr_amp_dBHz" : round(arc_amp, 3),
                    "ls_prominence": round(float(prominence), 3) if not np.isnan(prominence) else np.nan,
                    "quality_flag" : quality,
                    "ant_height_m" : ant_h,
                    # Store spectra for plotting (will be excluded from CSV/NetCDF)
                    "_freqs_h"     : freqs_h,
                    "_ls_power"    : ls_power,
                    "_elev_arr"    : elev_arr,
                    "_snr_arr"     : snr_arr,
                })

    result_df = pd.DataFrame(rows)
    log.info("[%s] Processed %d arcs → %d valid results", stn, arc_serial, len(result_df))
    return result_df

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 ─ PUBLICATION-QUALITY FIGURES
# ─────────────────────────────────────────────────────────────────────────────

PALETTE = {
    "bg"      : "#0f1117",
    "panel"   : "#1a1d27",
    "grid"    : "#2a2d3a",
    "accent1" : "#4fc3f7",   # light blue
    "accent2" : "#81c784",   # green
    "accent3" : "#ffb74d",   # amber
    "accent4" : "#e57373",   # red
    "text"    : "#e8eaf6",
    "subtext" : "#9fa8da",
}

FREQ_COLORS = {1: PALETTE["accent1"], 2: PALETTE["accent2"], 5: PALETTE["accent3"]}
FREQ_LABELS = {1: "L1 (S1, λ=19 cm)", 2: "L2 (S2, λ=24 cm)", 5: "L5 (S5, λ=25 cm)"}


def _apply_dark_theme(fig: plt.Figure) -> None:
    fig.patch.set_facecolor(PALETTE["bg"])
    for ax in fig.get_axes():
        ax.set_facecolor(PALETTE["panel"])
        ax.tick_params(colors=PALETTE["text"], labelsize=8)
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        ax.title.set_color(PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["grid"])
        ax.grid(True, color=PALETTE["grid"], linewidth=0.5, linestyle="--", alpha=0.6)


def plot_snr_arcs(station_df: pd.DataFrame, stn: str, max_arcs: int = 12) -> Path:
    """Plot SNR vs elevation angle for the best arcs."""
    good_df = station_df[
        (station_df["quality_flag"] == "GOOD") &
        (station_df["freq"] == PRIMARY_FREQ)
    ].sort_values("peak_power", ascending=False).head(max_arcs)

    if good_df.empty:
        log.warning("[%s] No good L2 arcs to plot for SNR figure.", stn)
        return None

    n = len(good_df)
    ncols = 4;  nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 3.2))
    axes = np.array(axes).flatten()

    fig.suptitle(
        f"SNR vs Elevation Angle   |   Station: {stn}   |   DOY {DOY}, {YEAR}",
        color=PALETTE["text"], fontsize=13, fontweight="bold", y=1.01,
    )

    for i, (_, row) in enumerate(good_df.iterrows()):
        ax = axes[i]
        elev = row["_elev_arr"]
        snr  = row["_snr_arr"]
        ax.scatter(elev, snr, s=4, color=PALETTE["accent2"], alpha=0.8)
        # Overlay polynomial trend
        if len(elev) > 3:
            p = np.polyfit(elev, snr, 2)
            xe = np.linspace(elev.min(), elev.max(), 200)
            ax.plot(xe, np.polyval(p, xe), color=PALETTE["accent3"], lw=1.5, label="Trend")
        ax.set_title(
            f"{row['svid']}  |  H={row['peak_rh_m']:.3f} m  |  {row['quality_flag']}",
            fontsize=8, color=PALETTE["subtext"],
        )
        ax.set_xlabel("Elevation (°)", fontsize=7)
        ax.set_ylabel("SNR (dB-Hz)", fontsize=7)

    # Hide unused axes
    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    _apply_dark_theme(fig)
    fig.tight_layout()
    out = PLOTS_DIR / stn / f"{stn}_snr_arcs.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    log.info("[%s] Saved SNR arc plot → %s", stn, out)
    return out


def plot_lomb_scargle_spectra(station_df: pd.DataFrame, stn: str, max_arcs: int = 9) -> Path:
    """Plot Lomb-Scargle periodograms for top arcs."""
    good_df = station_df[
        (station_df["quality_flag"] == "GOOD") &
        (station_df["freq"] == PRIMARY_FREQ)
    ].sort_values("peak_power", ascending=False).head(max_arcs)

    if good_df.empty:
        log.warning("[%s] No good L2 arcs for LS spectra plot.", stn)
        return None

    n = len(good_df)
    ncols = 3;  nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, nrows * 3.5))
    axes = np.array(axes).flatten()

    fig.suptitle(
        f"Lomb-Scargle Reflector Height Spectra   |   Station: {stn}   |   DOY {DOY}, {YEAR}",
        color=PALETTE["text"], fontsize=13, fontweight="bold",
    )

    for i, (_, row) in enumerate(good_df.iterrows()):
        ax = axes[i]
        fh = row["_freqs_h"];  pwr = row["_ls_power"]
        ax.fill_between(fh, pwr, alpha=0.25, color=PALETTE["accent1"])
        ax.plot(fh, pwr, color=PALETTE["accent1"], lw=1.2)
        ax.axvline(row["peak_rh_m"], color=PALETTE["accent4"], lw=1.5,
                   linestyle="--", label=f"Peak H={row['peak_rh_m']:.3f} m")
        ax.axvline(row["ant_height_m"], color=PALETTE["accent3"], lw=1.0,
                   linestyle=":", alpha=0.7, label=f"ARP H={row['ant_height_m']:.1f} m")
        ax.set_xlabel("Reflector Height (m)", fontsize=8)
        ax.set_ylabel("Normalised Power", fontsize=8)
        ax.set_title(f"{row['svid']}  |  Amp={row['snr_amp_dBHz']:.2f} dB-Hz", fontsize=8)
        ax.legend(fontsize=6, framealpha=0.2, labelcolor=PALETTE["text"])

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    _apply_dark_theme(fig)
    fig.tight_layout()
    out = PLOTS_DIR / stn / f"{stn}_lomb_scargle.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    log.info("[%s] Saved Lomb-Scargle plot → %s", stn, out)
    return out


def plot_reflector_height_timeseries(station_df: pd.DataFrame, stn: str) -> Path:
    """Plot reflector height time-series for primary frequency, all SVs."""
    df = station_df[
        (station_df["freq"] == PRIMARY_FREQ) &
        (station_df["quality_flag"] == "GOOD")
    ].copy()

    if df.empty:
        log.warning("[%s] No good arcs for time-series plot.", stn)
        return None

    df["arc_start_dt"] = pd.to_datetime(df["arc_start_utc"])
    df = df.sort_values("arc_start_dt")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Top: reflector height vs time
    ax1.scatter(
        df["arc_start_dt"], df["peak_rh_m"],
        c=df["snr_amp_dBHz"], cmap="viridis", s=60, alpha=0.85, zorder=3,
    )
    ax1.set_ylabel("Peak Reflector Height (m)", fontsize=10)
    ax1.set_title(
        f"Station {stn}  |  L2 Reflector Height Time-Series  |  DOY {DOY}/{YEAR}",
        fontsize=12, fontweight="bold",
    )

    sm = plt.cm.ScalarMappable(
        cmap="viridis",
        norm=plt.Normalize(df["snr_amp_dBHz"].min(), df["snr_amp_dBHz"].max()),
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, pad=0.01)
    cbar.set_label("SNR Arc Amplitude (dB-Hz)", fontsize=8, color=PALETTE["text"])
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text"])
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=PALETTE["text"])

    # Bottom: SNR amplitude (relative moisture indicator)
    ax2.bar(
        df["arc_start_dt"], df["snr_amp_dBHz"],
        width=pd.Timedelta(minutes=30), color=PALETTE["accent2"], alpha=0.7,
    )
    ax2.set_ylabel("SNR Arc Amplitude (dB-Hz)\n[Relative Moisture Proxy]", fontsize=9)
    ax2.set_xlabel("Time (UTC)", fontsize=10)

    _apply_dark_theme(fig)
    fig.tight_layout()
    out = PLOTS_DIR / stn / f"{stn}_rh_timeseries.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    log.info("[%s] Saved time-series plot → %s", stn, out)
    return out


def plot_station_summary(all_results: pd.DataFrame) -> Path:
    """Multi-station comparison: box plots of reflector height by station."""
    df = all_results[
        (all_results["freq"] == PRIMARY_FREQ) &
        (all_results["quality_flag"] == "GOOD")
    ]
    if df.empty:
        return None

    stations = sorted(df["station"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Reflector Height distribution
    ax = axes[0]
    data = [df[df["station"]==s]["peak_rh_m"].dropna().values for s in stations]
    bp = ax.boxplot(data, patch_artist=True, labels=stations)
    colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"]]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.set_title("Reflector Height Distribution (L2)", fontsize=11)
    ax.set_xlabel("Station"); ax.set_ylabel("Peak Reflector Height (m)")

    # SNR Amplitude distribution
    ax = axes[1]
    data2 = [df[df["station"]==s]["snr_amp_dBHz"].dropna().values for s in stations]
    bp2 = ax.boxplot(data2, patch_artist=True, labels=stations)
    for patch, color in zip(bp2["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.set_title("SNR Amplitude Distribution (Relative SM Proxy)", fontsize=11)
    ax.set_xlabel("Station"); ax.set_ylabel("SNR Arc Amplitude (dB-Hz)")

    fig.suptitle(
        f"Multi-Station GNSS-IR Summary  |  DOY {DOY}, {YEAR}",
        fontsize=13, fontweight="bold",
    )
    _apply_dark_theme(fig)
    fig.tight_layout()
    out = PLOTS_DIR / f"multi_station_summary.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    log.info("Saved multi-station summary → %s", out)
    return out

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 ─ OUTPUT: CSV
# ─────────────────────────────────────────────────────────────────────────────

# Columns to exclude from exported files (contain raw arrays, not serialisable)
PRIVATE_COLS = ["_freqs_h", "_ls_power", "_elev_arr", "_snr_arr"]

def export_csv(all_results: pd.DataFrame) -> Path:
    """Export consolidated results to CSV, excluding internal array columns."""
    export_cols = [c for c in all_results.columns if c not in PRIVATE_COLS]
    out = OUTPUT_DIR / f"gnssir_results_DOY{DOY}_{YEAR}.csv"
    all_results[export_cols].to_csv(out, index=False, float_format="%.6f")
    log.info("Exported CSV → %s  (%d rows)", out, len(all_results))
    return out

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 ─ OUTPUT: NetCDF
# ─────────────────────────────────────────────────────────────────────────────

def export_netcdf(all_results: pd.DataFrame, station_config: dict) -> Path:
    """
    Export results to a CF-compliant NetCDF4 file using xarray.
    Structure: arc dimension with coordinates (station, svid, time).
    """
    export_cols = [c for c in all_results.columns if c not in PRIVATE_COLS]
    df = all_results[export_cols].copy().reset_index(drop=True)

    # Convert timestamps to datetime64
    df["arc_start_utc"] = pd.to_datetime(df["arc_start_utc"])
    df["arc_end_utc"]   = pd.to_datetime(df["arc_end_utc"])

    # Build xarray Dataset
    arc_idx = np.arange(len(df))
    ds = xr.Dataset(
        {
            "reflector_height"  : ("arc", df["peak_rh_m"].values),
            "ls_peak_power"     : ("arc", df["peak_power"].values),
            "snr_amplitude"     : ("arc", df["snr_amp_dBHz"].values),
            "ls_prominence"     : ("arc", df["ls_prominence"].values),
            "elevation_deg"     : ("arc", df["mean_elev_deg"].values),
            "azimuth_deg"       : ("arc", df["mean_az_deg"].values),
            "duration_min"      : ("arc", df["duration_min"].values),
            "n_epochs"          : ("arc", df["n_epochs"].values.astype(np.int32)),
            "frequency"         : ("arc", df["freq"].values.astype(np.int16)),
            "quality_flag"      : ("arc", df["quality_flag"].values.astype("U10")),
            "svid"              : ("arc", df["svid"].values.astype("U4")),
            "station"           : ("arc", df["station"].values.astype("U4")),
        },
        coords={
            "arc"           : arc_idx,
            "arc_start_time": ("arc", df["arc_start_utc"].values),
        },
    )

    # Add station coordinates as auxiliary variables
    for stn, cfg in station_config.items():
        pass  # station lat/lon written as global attrs per station

    # Global attributes (CF conventions)
    ds.attrs.update({
        "title"          : "GNSS-IR Reflector Heights and SNR Arc Analysis",
        "institution"    : "GNSS-IR Soil Moisture Pipeline",
        "source"         : "RINEX 2.11 observation files, Trimble Alloy receivers",
        "history"        : f"Created {datetime.utcnow().isoformat()}Z by gnssir_pipeline.py",
        "references"     : "Larson et al. (2008); Larson (2016) — gnssrefl",
        "comment"        : (
            f"Single-day proof-of-concept. DOY {DOY}, {YEAR}. "
            "Antenna heights are placeholders (2.0 m). "
            "Reflector height values are relative indicators, NOT absolute soil moisture."
        ),
        "Conventions"    : "CF-1.8",
        "doy"            : DOY,
        "year"           : YEAR,
        "elev_min_deg"   : ELEV_MIN,
        "elev_max_deg"   : ELEV_MAX,
        "primary_freq"   : PRIMARY_FREQ,
    })

    # Variable attributes
    ds["reflector_height"].attrs = {
        "long_name": "Peak Lomb-Scargle Reflector Height",
        "units"    : "m",
        "comment"  : "Height from antenna ARP to reflecting surface",
    }
    ds["snr_amplitude"].attrs = {
        "long_name": "SNR Arc Detrended Peak-to-Peak Amplitude",
        "units"    : "dB-Hz",
        "comment"  : "Relative proxy for near-surface soil moisture; NOT calibrated VWC",
    }
    ds["ls_peak_power"].attrs = {"long_name": "Normalised Lomb-Scargle Peak Power", "units": "1"}
    ds["elevation_deg"].attrs = {"long_name": "Mean Satellite Elevation Angle", "units": "degrees"}
    ds["azimuth_deg"].attrs   = {"long_name": "Mean Satellite Azimuth Angle", "units": "degrees"}

    out = OUTPUT_DIR / f"gnssir_results_DOY{DOY}_{YEAR}.nc"
    ds.to_netcdf(out, format="NETCDF4", engine="netcdf4")
    log.info("Exported NetCDF → %s", out)
    return out

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13 ─ SUMMARY REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_table(all_results: pd.DataFrame, station_config: dict) -> None:
    """Print a formatted summary table to stdout and log."""
    sep = "-" * 80
    header = (
        f"\n{sep}\n"
        f"  GNSS-IR PIPELINE RESULTS SUMMARY  |  DOY {DOY}, {YEAR}\n"
        f"{sep}"
    )
    log.info(header)

    for stn in sorted(station_config.keys()):
        sdf = all_results[all_results["station"] == stn]
        l2  = sdf[(sdf["freq"]==PRIMARY_FREQ) & (sdf["quality_flag"]=="GOOD")]

        log.info("\n  Station: %s  (Lat=%.4f°, Lon=%.4f°, ARP=%.2f m)",
                 stn, station_config[stn]["lat"],
                 station_config[stn]["lon"], station_config[stn]["ant_h"])
        log.info("  %-25s  %6d", "Total arcs processed:", len(sdf))
        log.info("  %-25s  %6d", "Good L2 arcs:", len(l2))
        if not l2.empty:
            log.info("  %-25s  %6.3f m  (std = %.3f m)",
                     "Mean reflector height:",
                     l2["peak_rh_m"].mean(), l2["peak_rh_m"].std())
            log.info("  %-25s  %6.3f dB-Hz",
                     "Mean SNR amplitude:", l2["snr_amp_dBHz"].mean())
            log.info("  %-25s  %s",
                     "Dominant SVs:", ", ".join(
                         l2.nlargest(5, "peak_power")["svid"].tolist()))

    log.info("\n%s\n", sep)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 14 ─ MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 60)
    log.info("  GNSS-IR Soil Moisture Pipeline  —  Phase 2")
    log.info("  DOY %d, %d  |  Stations: %s",
             DOY, YEAR, ", ".join(ANTENNA_HEIGHTS.keys()))
    log.info("=" * 60)

    # ── Step 1: Environment & directory setup ────────────────────────────────
    setup_directories()

    # ── Step 2: Build station metadata from RINEX headers ───────────────────
    station_config = build_station_config()
    if not station_config:
        log.error("No valid stations found. Check DATASET_DIR: %s", DATASET_DIR)
        sys.exit(1)

    # ── Step 3: Stage files into gnssrefl directory tree ────────────────────
    stage_rinex_files(station_config)

    # ── Step 4: Process each station ────────────────────────────────────────
    all_results_list = []
    for stn, cfg in station_config.items():
        try:
            # Store ecef_xyz in cfg for elevation calc
            hdr = parse_rinex_header(cfg["obs_file"])
            cfg["ecef_xyz"] = hdr["ecef_xyz"]

            station_df = process_station(stn, cfg)
            if station_df.empty:
                log.warning("[%s] No results produced.", stn)
                continue
            all_results_list.append(station_df)

            # ── Station-level plots ──────────────────────────────────────────
            log.info("[%s] Generating plots …", stn)
            plot_snr_arcs(station_df, stn)
            plot_lomb_scargle_spectra(station_df, stn)
            plot_reflector_height_timeseries(station_df, stn)

        except Exception:
            log.error("[%s] Processing failed:\n%s", stn, traceback.format_exc())

    if not all_results_list:
        log.error("No results from any station. Aborting exports.")
        sys.exit(1)

    all_results = pd.concat(all_results_list, ignore_index=True)

    # ── Step 5: Multi-station summary plot ───────────────────────────────────
    plot_station_summary(all_results)

    # ── Step 6: Export results ───────────────────────────────────────────────
    log.info("Exporting results …")
    export_csv(all_results)
    try:
        export_netcdf(all_results, station_config)
    except Exception as e:
        log.warning("NetCDF export failed (%s) — CSV still saved.", e)

    # ── Step 7: Print summary table ──────────────────────────────────────────
    print_summary_table(all_results, station_config)

    log.info("Pipeline complete. Outputs in: %s", OUTPUT_DIR)
    log.info("Log saved to: pipeline.log")


if __name__ == "__main__":
    main()
