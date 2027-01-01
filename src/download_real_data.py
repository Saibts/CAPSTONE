"""Download and convert real public battery datasets into data/raw/.

Default source: NASA Ames PCoE Li-ion Battery Aging Dataset (B0005, B0006, B0007, B0018).
Converts real discharge cycles into the repository's canonical CSV schema:
    run_id, timestamp_s, voltage_V, current_A, temp_C, cycle_count, load_level, aux_load_active

Also includes clean instructions/hooks for adapting CALCE or Oxford CSV/MAT files
without changing training code.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.config_loader import get_project_root

NASA_ARCHIVE_URL = "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"
NASA_FALLBACK_RAW_BASE = (
    "https://raw.githubusercontent.com/anirudhkhatry/SOH-prediction-using-NASA-Dataset/master"
)
DEFAULT_NASA_CELLS = ("B0005", "B0006", "B0007", "B0018")


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    print(f"[DOWNLOAD] Fetching {url} -> {dest}")
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[DOWNLOAD] Saved {dest.name} ({size_mb:.2f} MB)")
    return dest


def _extract_nasa_mats(zip_path: Path, extract_dir: Path, cells: Tuple[str, ...]) -> Dict[str, Path]:
    """Extract requested NASA .mat files from the official archive (handles nested zips)."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    found: Dict[str, Path] = {}

    def _scan() -> None:
        for cell in cells:
            if cell not in found:
                matches = list(extract_dir.rglob(f"{cell}.mat"))
                if matches:
                    found[cell] = matches[0]

    _scan()
    if len(found) == len(cells):
        return found

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    # NASA archive contains nested zip files (e.g., 1. BatteryAgingARC-FY08Q4.zip)
    for inner_zip in sorted(extract_dir.rglob("*.zip")):
        if inner_zip.resolve() == zip_path.resolve():
            continue
        target = inner_zip.parent / inner_zip.stem
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(inner_zip, "r") as izf:
            izf.extractall(target)

    _scan()
    return found


def fetch_nasa_mat_files(
    external_dir: Path,
    cells: Tuple[str, ...] = DEFAULT_NASA_CELLS,
) -> Dict[str, Path]:
    """Ensure requested NASA .mat files exist locally under data/external/nasa/."""
    nasa_dir = external_dir / "nasa"
    nasa_dir.mkdir(parents=True, exist_ok=True)

    # Check if already present
    existing = {}
    for cell in cells:
        matches = list(nasa_dir.rglob(f"{cell}.mat"))
        if matches:
            existing[cell] = matches[0]
    if len(existing) == len(cells):
        print(f"[NASA] Using cached .mat files for {sorted(existing.keys())}")
        return existing

    # 1) Try official NASA S3 archive first
    zip_path = nasa_dir / "5_Battery_Data_Set.zip"
    try:
        if not zip_path.exists():
            _download_file(NASA_ARCHIVE_URL, zip_path)
        found = _extract_nasa_mats(zip_path, nasa_dir / "extracted", cells)
        if len(found) == len(cells):
            return found
    except Exception as exc:
        print(f"[NASA] Archive download/extract failed ({exc}); trying individual GitHub raw mirrors...")

    # 2) Fallback to individual raw .mat files
    found = dict(existing)
    for cell in cells:
        if cell in found:
            continue
        url = f"{NASA_FALLBACK_RAW_BASE}/{cell}.mat"
        dest = nasa_dir / f"{cell}.mat"
        _download_file(url, dest)
        found[cell] = dest
    return found


def convert_nasa_cell_to_runs(
    mat_path: Path,
    cell_id: str,
    raw_dir: Path,
    cycle_stride: int = 1,
    min_samples: int = 40,
    min_capacity_ah: float = 0.5,
) -> List[Dict[str, object]]:
    """Convert discharge cycles in one NASA .mat file into canonical CSV runs."""
    mat = loadmat(str(mat_path))
    if cell_id not in mat:
        raise KeyError(f"Expected MATLAB key '{cell_id}' in {mat_path.name}; found {list(mat.keys())}")

    cycles = mat[cell_id][0, 0]["cycle"][0]
    discharge_idx = 0
    summaries: List[Dict[str, object]] = []

    for cyc in cycles:
        ctype = str(cyc["type"][0]).strip().lower()
        if ctype != "discharge":
            continue
        discharge_idx += 1
        if cycle_stride > 1 and ((discharge_idx - 1) % cycle_stride != 0):
            continue

        data = cyc["data"][0, 0]
        time_s = np.asarray(data["Time"][0], dtype=np.float64)
        volt_v = np.asarray(data["Voltage_measured"][0], dtype=np.float64)
        curr_raw = np.asarray(data["Current_measured"][0], dtype=np.float64)
        temp_c = np.asarray(data["Temperature_measured"][0], dtype=np.float64)

        cap_arr = np.asarray(data["Capacity"][0], dtype=np.float64) if "Capacity" in data.dtype.names else np.array([])
        cap_ah_mat = float(cap_arr[0]) if cap_arr.size > 0 else float("nan")

        if len(time_s) < min_samples:
            continue

        # NASA records discharge current as NEGATIVE; convert to canonical positive discharge
        curr_a = -curr_raw

        # Trim trailing post-discharge zero-current rest points after main discharge ends
        # so Q_measured and SoC match the real discharge window cleanly.
        active_idx = np.where(curr_a > 0.05)[0]
        if len(active_idx) < min_samples:
            continue
        end_idx = int(active_idx[-1]) + 1
        time_s = time_s[:end_idx] - time_s[0]
        volt_v = volt_v[:end_idx]
        curr_a = np.clip(curr_a[:end_idx], 0.0, None)
        temp_c = temp_c[:end_idx]

        # Sanity check measured capacity via Coulomb counting
        dt = np.diff(time_s, prepend=0.0)
        q_coulomb = float(np.sum(curr_a * np.where(dt > 0, dt, 0.0)) / 3600.0)
        if q_coulomb < min_capacity_ah:
            continue

        # Ensure strictly increasing timestamps
        df = pd.DataFrame(
            {
                "run_id": f"{cell_id}_cyc{discharge_idx:03d}",
                "timestamp_s": time_s,
                "voltage_V": volt_v,
                "current_A": curr_a,
                "temp_C": temp_c,
                "cycle_count": discharge_idx,
                "load_level": "cc_2A",
                "aux_load_active": 0,
            }
        )
        df = df.dropna().drop_duplicates(subset=["timestamp_s"]).reset_index(drop=True)
        if len(df) < min_samples:
            continue

        out_csv = raw_dir / f"{cell_id}_cyc{discharge_idx:03d}.csv"
        df.to_csv(out_csv, index=False)

        summaries.append(
            {
                "run_id": f"{cell_id}_cyc{discharge_idx:03d}",
                "cell_id": cell_id,
                "cycle_count": discharge_idx,
                "n_rows": len(df),
                "duration_s": float(df["timestamp_s"].iloc[-1]),
                "median_dt_s": float(np.median(np.diff(df["timestamp_s"]))),
                "q_coulomb_ah": q_coulomb,
                "q_mat_ah": cap_ah_mat,
                "v_start": float(df["voltage_V"].iloc[0]),
                "v_end": float(df["voltage_V"].iloc[-1]),
                "t_min": float(df["temp_C"].min()),
                "t_max": float(df["temp_C"].max()),
            }
        )
    return summaries


def download_and_convert_real_data(
    source: str = "nasa",
    cells: Tuple[str, ...] = DEFAULT_NASA_CELLS,
    cycle_stride: int = 3,
    clear_raw_first: bool = True,
    raw_dir: Optional[Path] = None,
    external_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Download a public battery dataset and populate data/raw/ with canonical CSV runs."""
    root = get_project_root()
    raw_path = Path(raw_dir) if raw_dir is not None else (root / "data" / "raw")
    ext_path = Path(external_dir) if external_dir is not None else (root / "data" / "external")
    raw_path.mkdir(parents=True, exist_ok=True)
    ext_path.mkdir(parents=True, exist_ok=True)

    source_l = source.strip().lower()
    if source_l != "nasa":
        raise NotImplementedError(
            f"Source '{source}' is not automated yet. Automated download currently supports 'nasa' "
            f"(NASA PCoE Li-ion Battery Dataset). For CALCE or Oxford CSVs, drop files into data/raw/ "
            f"and configure 'logging.column_mapping' in config/battery_config.yaml."
        )

    mat_files = fetch_nasa_mat_files(ext_path, cells=cells)

    if clear_raw_first:
        # Remove old synthetic CSVs cleanly so training uses 100% real measurements only
        removed = 0
        for old_csv in raw_path.glob("*.csv"):
            old_csv.unlink()
            removed += 1
        if removed:
            print(f"[REAL] Cleared {removed} previous CSV file(s) from {raw_path}")

    all_summaries: List[Dict[str, object]] = []
    for cell_id in cells:
        summ = convert_nasa_cell_to_runs(
            mat_path=mat_files[cell_id],
            cell_id=cell_id,
            raw_dir=raw_path,
            cycle_stride=cycle_stride,
        )
        all_summaries.extend(summ)
        if summ:
            qs = [float(s["q_coulomb_ah"]) for s in summ]
            vs = [float(s["v_end"]) for s in summ]
            dts = [float(s["median_dt_s"]) for s in summ]
            print(
                f"[NASA] {cell_id}: {len(summ):3d} discharge runs | "
                f"Q={min(qs):.3f}..{max(qs):.3f} Ah | "
                f"v_end={min(vs):.2f}..{max(vs):.2f} V | "
                f"median_dt={np.median(dts):.2f} s"
            )

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(ext_path / "nasa_manifest.csv", index=False)
    print(f"[REAL] Exported {len(summary_df)} real NASA PCoE discharge CSVs to {raw_path}")
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and convert real public battery datasets.")
    parser.add_argument("--source", type=str, default="nasa", help="Dataset source (default: nasa)")
    parser.add_argument(
        "--cells",
        nargs="+",
        default=list(DEFAULT_NASA_CELLS),
        help="NASA cell IDs (default: B0005 B0006 B0007 B0018)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=3,
        help="Export every Nth discharge cycle per cell (default: 3; use 1 for all cycles)",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Do not delete existing CSVs in data/raw/ before exporting",
    )
    args = parser.parse_args()
    download_and_convert_real_data(
        source=args.source,
        cells=tuple(args.cells),
        cycle_stride=args.stride,
        clear_raw_first=not args.keep_existing,
    )


if __name__ == "__main__":
    main()
