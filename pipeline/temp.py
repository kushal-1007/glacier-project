import numpy as np
from pipeline.preprocess import preprocess_for_pixel


def compute_ocean_temperature_index(image_path):
    """
    Process 3 - Ocean Temperature Index

    Reads one Bay of Bengal satellite image (false color / infrared
    rendering from NASA Worldview) and returns a 0-100 temperature
    index based on the mean red channel intensity of ocean pixels.

    In this infrared rendering ocean appears red:
      R >= 150  (strong red signal)
      G < 80    (low green - distinguishes ocean from land/cloud)
      B < 30    (near-zero blue)

    Higher mean R = warmer ocean surface.
    Formula: (mean_R - 150) / 105 * 100  clamped to 0-100.
    """
    R, G, B, total_pixels, _ = preprocess_for_pixel(image_path)

    ocean_mask   = (R >= 150) & (G < 80) & (B < 30)
    ocean_pixels = ocean_mask.sum()

    if ocean_pixels == 0:
        return {
            'image':             image_path,
            'ocean_pixels':      0,
            'total_pixels':      int(total_pixels),
            'mean_R':            None,
            'temperature_index': None,
            'status':            'NO_OCEAN_PIXELS',
        }

    mean_R            = float(R[ocean_mask].mean())
    temperature_index = round(np.clip((mean_R - 150) / 105 * 100, 0, 100), 2)

    return {
        'image':             image_path,
        'ocean_pixels':      int(ocean_pixels),
        'total_pixels':      int(total_pixels),
        'mean_R':            round(mean_R, 2),
        'temperature_index': temperature_index,
        'status':            'OK',
    }


if __name__ == "__main__":
    import os
    import glob

    image_dir = "sea level images"
    paths     = sorted(glob.glob(os.path.join(image_dir, "bay_*.jpg")))

    if not paths:
        print(f"No bay images found in '{image_dir}/'")
    else:
        print("=== PROCESS 3 — OCEAN TEMPERATURE INDEX ===\n")
        print(f"{'Image':<22} {'Ocean px':>12} {'Mean R':>8} {'Temp Index':>12}")
        print("-" * 58)
        for path in paths:
            r     = compute_ocean_temperature_index(path)
            fname = os.path.basename(r['image'])
            if r['status'] == 'OK':
                print(f"{fname:<22} {r['ocean_pixels']:>12,} "
                      f"{r['mean_R']:>8.2f} {r['temperature_index']:>11.2f}%")
            else:
                print(f"{fname:<22} {'—':>12} {'—':>8} {'NO OCEAN PIXELS':>12}")