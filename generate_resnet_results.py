"""Runs the trained ResNet18 + Grad-CAM over every glacier image and writes
results/resnet_classifications.json. Run after train_resnet.py, or whenever
new glacier images arrive."""

import glob
import json
import os
from pathlib import Path

from pipeline.resnet_model import load_trained_model, GLACIER_DIRS, GLACIER_FILENAME_PREFIX, CLASS_NAMES
from pipeline.gradcam import generate_heatmap

PROJECT_ROOT = Path(__file__).resolve().parent
HEATMAP_DIR = PROJECT_ROOT / "results" / "heatmaps"
OUT_JSON = PROJECT_ROOT / "results" / "resnet_classifications.json"


def parse_stem(fname):
    # e.g. "gangotri_2010_OCT" -> location="gangotri", year=2010
    stem = os.path.splitext(fname)[0]
    parts = stem.split("_")
    location = parts[0]
    year = int(parts[1])
    return stem, location, year


def main():
    model = load_trained_model()
    results = []

    for d in GLACIER_DIRS:
        for image_path in sorted(glob.glob(str(d / f"{GLACIER_FILENAME_PREFIX}*.jpg"))):
            fname = os.path.basename(image_path)
            stem, location, year = parse_stem(fname)
            heatmap_path = HEATMAP_DIR / f"{stem}_heatmap.jpg"

            result = generate_heatmap(model, image_path, out_path=heatmap_path)

            results.append({
                "stem": stem,
                "location": location,
                "year": year,
                "image_path": os.path.relpath(image_path, PROJECT_ROOT),
                "heatmap_path": os.path.relpath(heatmap_path, PROJECT_ROOT),
                "predicted_label": CLASS_NAMES[result["predicted_class_idx"]],
                "confidence": round(result["confidence"], 4),
            })
            print(f"{stem:<28} -> {CLASS_NAMES[result['predicted_class_idx']]:<12} {result['confidence']:.3f}")

    results.sort(key=lambda r: (r["location"], r["year"]))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {len(results)} results to {OUT_JSON}")


if __name__ == "__main__":
    main()
