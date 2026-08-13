import glob
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from pipeline.preprocess import preprocess_for_pixel
except ModuleNotFoundError:
    from preprocess import preprocess_for_pixel

Cloud_threshold = 30.0

def detect_cloud_coverage(R,G,B, total_pixels):
    cloud_mask = (
        (R > 220) & (G > 220) & (B > 220) &
        (np.abs(R - B) < 15)
    )
    cloud_pixels = cloud_mask.sum()
    cloud_pct = (cloud_pixels / total_pixels) * 100
    return cloud_pct, cloud_mask

def glacier_pixel_mask(R, G, B):
   glacier_mask = (
        (R > 150) & (G > 150) & (B > 150) &
        (np.abs(R - B) < 40)
    )
   return glacier_mask

def compute_coverage(image_path, cloud_threshold=Cloud_threshold):
    R, G, B, total_pixels, img = preprocess_for_pixel(image_path)
    cloud_pct, _ = detect_cloud_coverage(R, G, B, total_pixels)

    if cloud_pct > cloud_threshold:
        # "Yes" branch: flag as excluded, do not compute coverage
        return {
            'image': image_path,
            'cloud_pct': round(cloud_pct, 2),
            'status': 'EXCLUDED',
            'glacier_coverage_pct': None,
            'reason': f'cloud coverage {cloud_pct:.1f}% exceeds {cloud_threshold}% threshold'
        }

    # "No" branch: proceed to glacier detection 
    mask = glacier_pixel_mask(R, G, B)
    glacier_pixels = mask.sum()
    coverage_pct = (glacier_pixels / total_pixels) * 100

    return {
            'image': image_path,
            'cloud_pct': round(cloud_pct, 2),
            'status': 'OK',
            'glacier_coverage_pct': round(float(coverage_pct), 2),
            'glacier_pixels': int(glacier_pixels),
            'total_pixels': int(total_pixels)
        }



def compute_glacier_coverage(image_path, cloud_threshold=Cloud_threshold):
    return compute_coverage(image_path, cloud_threshold)

# if __name__ == "__main__":
  

#     image_dir = os.path.join(os.path.dirname(__file__), "images")
#     glacier_images = sorted(glob.glob(os.path.join(image_dir, "gangotri_*.jpg")))

#     print("=== PROCESS 2 - GLACIER COVERAGE MEASUREMENT ===\n")
#     print(f"{'Image':<28} {'Cloud%':>8} {'Coverage%':>11}")
#     print("-" * 62)

#     for path in glacier_images:
#         result = compute_coverage(path)
#         fname = os.path.basename(path)
#         cov = result['glacier_coverage_pct']
#         cov_str = f"{cov:.2f}%" if cov is not None else "-"
#         print(f"{fname:<28} {result['cloud_pct']:>7.2f}%  {cov_str:>11}")