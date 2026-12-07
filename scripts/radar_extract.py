"""T4 batch extraction and gate verification for RRBF-KMA 4 km radar (CLAUDE.md sections 3 & 8).

Owner: T4.

Downloads RRBF-KMA monthly YYYYMM.tar.gz archives (June-September 2016-2023, 32 months)
and the Part 2 lat/lon grid file from Zenodo (DOIs 10.5281/zenodo.19491708 and 19562910),
converts KST -> UTC (-9 h), averages six 10-minute RR frames per UTC hour, masks fill
values before averaging, 8x8 block-averages on the native Lambert Conformal grid (no
reprojection), crops a fixed 128 x 128 central Korea / Chungcheong box, interpolates
ARCO-ERA5 hourly precipitation onto the cropped radar lat/lon points, deletes each raw
.tar.gz immediately after processing, and saves resumable per-month files under
MyDrive/aml/radar/monthly/YYYYMM.npz.

Examples:
    PYTHONPATH=src python scripts/radar_extract.py --months 202307 --plot-alignment
    PYTHONPATH=src python scripts/radar_extract.py --verify --plot-alignment
    PYTHONPATH=src python scripts/radar_extract.py --inspect-zenodo
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from aml import radar


def parse_months_arg(raw_months: list[str] | None) -> list[str]:
    """Parse --months (space- and/or comma-separated YYYYMM tokens); default all 32 months."""
    if not raw_months:
        return list(radar.ALL_MONTHS)
    tokens: list[str] = []
    for item in raw_months:
        for part in item.split(","):
            s = part.strip()
            if s:
                if not re.fullmatch(r"\d{6}", s):
                    raise ValueError(f"invalid month {s!r}; expected YYYYMM (e.g. 202307)")
                tokens.append(s)
    if not tokens:
        return list(radar.ALL_MONTHS)
    # Preserve order while deduplicating
    return list(dict.fromkeys(tokens))


def ensure_crop_spec(
    catalog: dict[str, dict] | None = None,
    grid_file: Path | None = None,
    overwrite_grid: bool = False,
) -> radar.CropSpec:
    """Load cached 4 km 128 x 128 CropSpec from Drive, or build it from the Part 2 grid file."""
    cache = radar.grid_cache_path()
    if cache.exists() and not overwrite_grid and grid_file is None:
        return radar.load_crop_spec(cache)

    if grid_file is not None:
        raw_path = Path(grid_file)
    else:
        if catalog is None:
            catalog = radar.resolve_zenodo_catalog()
        grid_name = radar.find_grid_filename(catalog)
        raw_path = radar.raw_grid_dir() / grid_name
        if not raw_path.exists() or overwrite_grid:
            print(f"Downloading Part 2 grid file: {grid_name} ...")
            radar.download_file(catalog[grid_name]["url"], raw_path)

    print(f"Loading native radar grid from {raw_path} ...")
    native_lat, native_lon = radar.load_native_grid(raw_path)
    spec = radar.build_crop_spec(native_lat, native_lon)
    radar.save_crop_spec(spec, cache)
    print(
        f"Cached fixed {spec.lat.shape[0]}x{spec.lat.shape[1]} 4 km crop: "
        f"native={spec.native_shape}, grid4={spec.grid4_shape}, "
        f"y=[{spec.y0}:{spec.y1}], x=[{spec.x0}:{spec.x1}], "
        f"lat=[{spec.lat.min():.2f}, {spec.lat.max():.2f}], "
        f"lon=[{spec.lon.min():.2f}, {spec.lon.max():.2f}]"
    )
    return spec


def extract_month(
    ym: str,
    spec: radar.CropSpec,
    catalog: dict[str, dict],
    work_dir: Path,
    overwrite: bool = False,
    keep_raw: bool = False,
    min_frames: int = radar.MIN_HOUR_FRAMES,
    era5_fetcher=None,
    pre_downloaded_tar: Path | None = None,
) -> dict:
    """Download, extract, align with ERA5, save atomically, and delete raw .tar.gz for one month."""
    out_path = radar.month_path(ym)
    if out_path.exists() and not overwrite:
        report = radar.verify_month_file(out_path)
        print(f"[{ym}] skip (already saved): {report['n_hours']} h, valid={report['valid_frac']:.3f}")
        return {"month": ym, "skipped": True, "verify": report}

    tar_name = f"{ym}.tar.gz"
    if tar_name not in catalog:
        raise KeyError(
            f"{tar_name} not found in Zenodo catalog (records {radar.ZENODO_PART1_ID} & {radar.ZENODO_PART2_ID})"
        )

    t0 = time.monotonic()
    tar_path = Path(pre_downloaded_tar) if pre_downloaded_tar is not None else (Path(work_dir) / tar_name)
    try:
        if pre_downloaded_tar is None:
            size_mb = catalog[tar_name]["size"] / (1024 * 1024)
            print(f"[{ym}] downloading {tar_name} ({size_mb:.1f} MB) ...", flush=True)
            radar.download_file(
                catalog[tar_name]["url"], tar_path, expected_size=catalog[tar_name].get("size") or None
            )
            dl_s = time.monotonic() - t0
            print(f"[{ym}] downloaded in {dl_s:.1f}s; aggregating 10-min frames on native grid ...", flush=True)
        else:
            print(f"[{ym}] using prefetched {tar_path.name}; aggregating 10-min frames on native grid ...", flush=True)
        Y, mask, t, n_frames = radar.aggregate_month_tarball(
            tar_path, spec, min_frames=min_frames
        )
    finally:
        if not keep_raw and tar_path.exists():
            tar_path.unlink()
            print(f"[{ym}] deleted raw archive {tar_path.name}", flush=True)

    print(f"[{ym}] aggregated {len(t)} UTC hours; fetching & interpolating ARCO-ERA5 ...", flush=True)
    fetcher = era5_fetcher or radar.fetch_era5_for_hours
    X = fetcher(t, spec.lat, spec.lon)

    radar.save_month_npz(ym, X, Y, mask, t, spec, n_frames, out_path=out_path)
    verify = radar.verify_month_file(out_path)
    elapsed = time.monotonic() - t0
    print(
        f"[{ym}] saved {out_path.name} in {elapsed:.1f}s | "
        f"hours={verify['n_hours']} valid={verify['valid_frac']:.3f} "
        f"y_max={verify['y_max_mmh']:.1f} y_mean={verify['y_mean_valid_mmh']:.3f} "
        f"x_mean={verify['x_mean_valid_mmh']:.3f} ok={verify['ok']}",
        flush=True,
    )
    if not verify["ok"]:
        raise RuntimeError(f"[{ym}] verification failed: {verify}")
    return {"month": ym, "skipped": False, "elapsed_s": round(elapsed, 1), "verify": verify}


def extract_months(
    months: list[str],
    spec: radar.CropSpec,
    catalog: dict[str, dict],
    work_dir: Path,
    overwrite: bool = False,
    keep_raw: bool = False,
    min_frames: int = radar.MIN_HOUR_FRAMES,
    prefetch: bool = True,
    era5_fetcher=None,
) -> list[dict]:
    """Extract multiple months, optionally prefetching the next tarball in a background thread."""
    results: list[dict] = []
    pending: list[str] = []
    for ym in months:
        out_path = radar.month_path(ym)
        if out_path.exists() and not overwrite:
            report = radar.verify_month_file(out_path)
            print(f"[{ym}] skip (already saved): {report['n_hours']} h, valid={report['valid_frac']:.3f}", flush=True)
            results.append({"month": ym, "skipped": True, "verify": report})
        else:
            pending.append(ym)

    if not pending:
        return results

    if not prefetch or len(pending) == 1:
        for ym in pending:
            results.append(extract_month(
                ym, spec, catalog, work_dir,
                overwrite=overwrite, keep_raw=keep_raw,
                min_frames=min_frames, era5_fetcher=era5_fetcher,
            ))
        return results

    def _download(ym: str) -> Path:
        tar_name = f"{ym}.tar.gz"
        if tar_name not in catalog:
            raise KeyError(
                f"{tar_name} not found in Zenodo catalog (records {radar.ZENODO_PART1_ID} & {radar.ZENODO_PART2_ID})"
            )
        dst = Path(work_dir) / tar_name
        size_mb = catalog[tar_name]["size"] / (1024 * 1024)
        print(f"[{ym}] prefetching {tar_name} ({size_mb:.1f} MB) ...", flush=True)
        t_dl = time.monotonic()
        radar.download_file(
            catalog[tar_name]["url"], dst, expected_size=catalog[tar_name].get("size") or None
        )
        print(f"[{ym}] prefetched {tar_name} in {time.monotonic() - t_dl:.1f}s", flush=True)
        return dst

    with ThreadPoolExecutor(max_workers=1) as pool:
        cur_fut = pool.submit(_download, pending[0])
        next_fut = None
        try:
            for i, ym in enumerate(pending):
                tar_path = cur_fut.result()
                if i + 1 < len(pending):
                    next_fut = pool.submit(_download, pending[i + 1])
                else:
                    next_fut = None
                results.append(extract_month(
                    ym, spec, catalog, work_dir,
                    overwrite=overwrite, keep_raw=keep_raw,
                    min_frames=min_frames, era5_fetcher=era5_fetcher,
                    pre_downloaded_tar=tar_path,
                ))
                cur_fut = next_fut
        finally:
            if not keep_raw and next_fut is not None and next_fut.done() and not next_fut.cancelled():
                try:
                    p = next_fut.result()
                    if p.exists():
                        p.unlink()
                except Exception:
                    pass
    return results


def inspect_zenodo() -> dict:
    """Print available non-monthly files and monthly archive coverage from Zenodo Part 1 & 2."""
    catalog = radar.resolve_zenodo_catalog()
    monthly_re = re.compile(r"^\d{6}\.tar\.gz$")
    non_monthly = sorted(k for k in catalog if not monthly_re.match(k))
    present_target = [m for m in radar.ALL_MONTHS if f"{m}.tar.gz" in catalog]
    missing_target = [m for m in radar.ALL_MONTHS if f"{m}.tar.gz" not in catalog]
    detected_grid = None
    try:
        detected_grid = radar.find_grid_filename(catalog)
    except FileNotFoundError:
        pass
    info = {
        "part1_record": radar.ZENODO_PART1_ID,
        "part2_record": radar.ZENODO_PART2_ID,
        "total_files": len(catalog),
        "non_monthly_files": non_monthly,
        "detected_grid_file": detected_grid,
        "target_months_present": len(present_target),
        "target_months_missing": missing_target,
    }
    print(json.dumps(info, indent=2))
    return info


def main() -> None:
    p = argparse.ArgumentParser(description="T4 RRBF-KMA 4 km radar extraction and gate check.")
    p.add_argument(
        "--months",
        nargs="+",
        default=None,
        help="Months to extract as YYYYMM (e.g. --months 202307). Default: all 32 Jun-Sep 2016-2023.",
    )
    p.add_argument("--overwrite", action="store_true", help="Re-extract months already on Drive.")
    p.add_argument("--overwrite-grid", action="store_true", help="Rebuild cached 4 km crop spec.")
    p.add_argument("--grid-file", type=Path, default=None, help="Local path to Part 2 lat/lon grid file.")
    p.add_argument("--work-dir", type=Path, default=None, help="Temp dir for raw .tar.gz downloads.")
    p.add_argument("--keep-raw", action="store_true", help="Keep raw .tar.gz after extraction (debug only).")
    p.add_argument("--no-prefetch", action="store_true",
                   help="Disable background prefetching of the next month's tarball.")
    p.add_argument("--min-frames", type=int, default=radar.MIN_HOUR_FRAMES,
                   help="Minimum 10-min frames required per UTC hour (default: 6).")
    p.add_argument("--plot-alignment", action="store_true",
                   help="Save 2023-07-15T00 UTC alignment figure if 202307.npz is present.")
    p.add_argument("--verify", action="store_true",
                   help="Verify saved months and write radar/gate_report.json (skip extraction if --verify-only).")
    p.add_argument("--verify-only", action="store_true",
                   help="Skip extraction and only run gate verification (+ optional alignment plot).")
    p.add_argument("--inspect-zenodo", action="store_true",
                   help="Print Zenodo Part 1 & 2 file metadata and exit.")
    a = p.parse_args()

    if a.inspect_zenodo:
        inspect_zenodo()
        return

    months = parse_months_arg(a.months)

    if not a.verify_only:
        catalog = radar.resolve_zenodo_catalog()
        spec = ensure_crop_spec(catalog=catalog, grid_file=a.grid_file, overwrite_grid=a.overwrite_grid)
        if a.work_dir is not None:
            work_dir = Path(a.work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)
            extract_months(
                months, spec, catalog, work_dir,
                overwrite=a.overwrite, keep_raw=a.keep_raw,
                min_frames=a.min_frames, prefetch=not a.no_prefetch,
            )
        else:
            with tempfile.TemporaryDirectory(prefix="radar_t4_") as td:
                work_dir = Path(td)
                extract_months(
                    months, spec, catalog, work_dir,
                    overwrite=a.overwrite, keep_raw=a.keep_raw,
                    min_frames=a.min_frames, prefetch=not a.no_prefetch,
                )

    july_path = radar.month_path("202307")
    if july_path.exists() and (a.plot_alignment or "202307" in months):
        align = radar.alignment_check_month(july_path)
        print("July 2023 alignment check:", json.dumps(align, indent=2))
        if a.plot_alignment or "202307" in months:
            fig_path = radar.save_alignment_figure(july_path)
            print(f"wrote {fig_path}")
        if not align.get("ok"):
            raise SystemExit(
                f"ALIGNMENT CHECK FAILED for 2023-07-15T00 UTC: {align}. Inspect {radar.alignment_figure_path()}."
            )

    if a.verify or a.verify_only or len(months) == len(radar.ALL_MONTHS):
        check_months = radar.ALL_MONTHS if (a.verify or a.verify_only) else months
        report = radar.verify_gate(expected_months=check_months)
        out_json = radar.gate_report_path()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n")
        summary = {k: v for k, v in report.items() if k != "months"}
        print("Gate report summary:", json.dumps(summary, indent=2))
        print(f"wrote {out_json}")
        if not report["gate_passed"] and (a.verify or a.verify_only):
            raise SystemExit("T4 GATE NOT YET PASSED: see gate_report.json")


if __name__ == "__main__":
    main()
