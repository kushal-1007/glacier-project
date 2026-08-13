import os
import glob
from pipeline.coverage import compute_glacier_coverage

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(SCRIPT_DIR, "images-april")

glacier_images = sorted(glob.glob(os.path.join(IMAGE_DIR, "gangotri_*.jpg")))

print(f"Looking for images in: {IMAGE_DIR}")
print(f"Found {len(glacier_images)} glacier images\n")

if len(glacier_images) == 0:
    print("No images found. Check that your .jpg files are directly")
    print("inside the 'images-april' folder, named like gangotri_2020_OCT.jpg")
else:
    print(f"{'Image':<28} {'Cloud%':>8} {'Coverage%':>11}")
    print("-" * 56)

    for path in glacier_images:
        # cloud_threshold=100 means no image is ever excluded —
        # 100% cloud cover is the maximum possible, so this condition
        # never triggers the EXCLUDED branch in coverage.py
        result = compute_glacier_coverage(path, cloud_threshold=100)
        fname = os.path.basename(path)
        cov = result['glacier_coverage_pct']
        cov_str = f"{cov:.2f}%" if cov is not None else "—"
        print(f"{fname:<28} {result['cloud_pct']:>7.2f}%  {cov_str:>11}")