import numpy as np
from pipeline.preprocess import preprocess_for_pixel


def compute_sea_level_anomaly_index(image_path):
    """
    Process 4 - Sea Level Anomaly Index

    Reads one Bay of Bengal satellite image (false colour infrared)
    and returns a sea level anomaly index as a percentage of ocean
    pixels showing elevated sea surface height (SSHA).

    Two-step pixel classification:
      Ocean mask : R >= 150, G < 100, B < 80
        → warm red ocean pixels in infrared rendering

      SSHA mask  : G >= 100, R >= 80, B < 80
        → pixels with elevated green signal relative to ocean baseline,
          indicating sea surface height anomaly areas

    Index = SSHA pixels / ocean pixels * 100

    Higher index = larger proportion of the ocean showing elevated
    sea surface height = more pronounced sea level anomaly.
    """
    R, G, B, total_pixels, _ = preprocess_for_pixel(image_path)

    ocean_mask = (R >= 150) & (G < 100) & (B < 80)
    ssha_mask  = (G >= 100) & (R >= 80)  & (B < 80)

    ocean_pixels = int(ocean_mask.sum())
    ssha_pixels  = int(ssha_mask.sum())

    if ocean_pixels == 0:
        return {
            'image':        image_path,
            'ocean_pixels': 0,
            'ssha_pixels':  0,
            'total_pixels': int(total_pixels),
            'ssha_index':   None,
            'status':       'NO_OCEAN_PIXELS',
        }

    ssha_index = round(float(ssha_pixels / ocean_pixels * 100), 4)

    return {
        'image':        image_path,
        'ocean_pixels': ocean_pixels,
        'ssha_pixels':  ssha_pixels,
        'total_pixels': int(total_pixels),
        'ssha_index':   ssha_index,
        'status':       'OK',
    }


if __name__ == "__main__":
    import os
    import glob

    image_dir = "sea level images"
    paths     = sorted(glob.glob(os.path.join(image_dir, "bay_*.jpg")))

    if not paths:
        print(f"No bay images found in '{image_dir}/'")
    else:
        print("=== PROCESS 4 — SEA LEVEL ANOMALY INDEX ===\n")
        print(f"{'Image':<22} {'Ocean px':>12} {'SSHA px':>10} {'SSHA Index':>12}")
        print("-" * 60)

        for path in paths:
            r     = compute_sea_level_anomaly_index(path)
            fname = os.path.basename(r['image'])
            if r['status'] == 'OK':
                print(f"{fname:<22} {r['ocean_pixels']:>12,} "
                      f"{r['ssha_pixels']:>10,} {r['ssha_index']:>11.4f}%")
            else:
                print(f"{fname:<22} {'—':>12} {'—':>10} {'NO OCEAN':>12}")