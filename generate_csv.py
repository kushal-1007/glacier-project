"""
generate_csv.py — Process 5: Coverage CSV Generation

Exports the project's computed data to CSV files for reproducibility,
external analysis (Excel, pandas, R), or as a future RAG document source
for the chatbot.

Deliberately reuses the SAME functions app.py already imports from
chart.py and pipeline/ — this script does no independent computation,
so its output can never disagree with what the live dashboard shows.

Usage:
    python3 generate_csv.py
    python3 generate_csv.py --out-dir results

Produces THREE files in the output directory:
    coverage_master.csv   — one row per year, all signals combined
    coverage_only.csv      — full per-image coverage detail (all labels,
                              not just the one selected per year)
    yoy_change.csv          — year-over-year glacier coverage change
"""

import os
import csv
import glob
import argparse

from chart import load_all_coverage, select_one_per_year, compute_yoy
from pipeline.temp import compute_ocean_temperature_index
from pipeline.sealevel import compute_sea_level_anomaly_index

SEA_LEVEL_DIR = "sea level images"


def _load_temp_and_sealevel():
    """Same pattern app.py uses: run both pipelines over every bay image."""
    paths = sorted(glob.glob(os.path.join(SEA_LEVEL_DIR, "bay_*.jpg")))
    temp_results = [compute_ocean_temperature_index(p) for p in paths]
    sealevel_results = [compute_sea_level_anomaly_index(p) for p in paths]
    return temp_results, sealevel_results


def _year_from_bay_image(path):
    """Bay filenames are bay_<year>_<MON>.jpg — same parsing app.py uses
    for /ai_insights, kept consistent here rather than reinvented."""
    return int(os.path.basename(path).split("_")[1])


def write_coverage_master(out_dir):
    """One row per year: coverage + temperature + sea level side by side,
    wherever that year has a reading for a given signal (blank if not)."""
    rows = load_all_coverage()
    primary, _ = select_one_per_year(rows)
    coverage_by_year = {r["year"]: r for r in primary}

    temp_results, sealevel_results = _load_temp_and_sealevel()
    temp_by_year = {
        _year_from_bay_image(r["image"]): r
        for r in temp_results if r["status"] == "OK"
    }
    sealevel_by_year = {
        _year_from_bay_image(r["image"]): r
        for r in sealevel_results if r["status"] == "OK"
    }

    all_years = sorted(
        set(coverage_by_year) | set(temp_by_year) | set(sealevel_by_year)
    )

    out_path = os.path.join(out_dir, "coverage_master.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "year",
            "glacier_coverage_pct", "coverage_label", "cloud_pct", "month",
            "ocean_temperature_index", "mean_R_ocean",
            "sea_level_ssha_index",
        ])
        for year in all_years:
            cov = coverage_by_year.get(year, {})
            tmp = temp_by_year.get(year, {})
            sea = sealevel_by_year.get(year, {})
            writer.writerow([
                year,
                cov.get("coverage", ""), cov.get("label", ""),
                cov.get("cloud", ""), cov.get("month", ""),
                tmp.get("temperature_index", ""), tmp.get("mean_R", ""),
                sea.get("ssha_index", ""),
            ])

    print(f"  {out_path}  ({len(all_years)} years)")


def write_coverage_only(out_dir):
    """Every satellite image's raw coverage reading, not just the one
    selected per year — useful for auditing which images existed and
    whether they were cloud-flagged, before the one-per-year selection
    and CLEAN/SHADOW/BACKUP/CLOUDY labeling happens.

    Uses 'cloudy' (verified present on every raw row from
    load_all_coverage), NOT 'label' — label is only assigned later, per
    year, to whichever single candidate select_one_per_year() picks."""
    rows = load_all_coverage()

    out_path = os.path.join(out_dir, "coverage_only.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "month", "coverage_pct", "cloud_pct", "cloud_flagged", "path"])
        for r in sorted(rows, key=lambda r: (r["year"], r["month"])):
            writer.writerow([
                r["year"], r["month"], r["coverage"], r["cloud"],
                r["cloudy"], r["path"],
            ])

    print(f"  {out_path}  ({len(rows)} images)")


def write_yoy_change(out_dir):
    """Year-over-year glacier coverage change — now calling the REAL
    compute_yoy() from chart.py directly (its exact return structure was
    verified from source, not guessed), so this is guaranteed to match
    what the dashboard's Panel 2 chart computes."""
    rows = load_all_coverage()
    primary, _ = select_one_per_year(rows)
    diffs = compute_yoy(primary)

    out_path = os.path.join(out_dir, "yoy_change.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "from_year", "to_year", "from_coverage_pct", "to_coverage_pct",
            "from_label", "to_label", "change_pct", "direction", "reliable",
        ])
        for d in diffs:
            writer.writerow([
                d["from_year"], d["to_year"],
                d["from_coverage"], d["to_coverage"],
                d["from_label"], d["to_label"],
                d["change"], d["direction"], d["reliable"],
            ])

    print(f"  {out_path}  ({len(diffs)} transitions)")


def main():
    parser = argparse.ArgumentParser(description="Export project data to CSV (Process 5)")
    parser.add_argument("--out-dir", default="results",
                         help="Output directory (default: results/)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Generating CSVs into {args.out_dir}/ ...")
    write_coverage_master(args.out_dir)
    write_coverage_only(args.out_dir)
    write_yoy_change(args.out_dir)
    print("Done.")


if __name__ == "__main__":
    main()