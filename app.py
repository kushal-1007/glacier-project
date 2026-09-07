"""
app.py - combined dashboard server + GIBS image fetcher.

Run modes:
    python app.py serve                                           -> starts the Flask dashboard (default)
    python app.py fetch --start 2015 --end 2020                   -> fetch both sources for those years
    python app.py fetch --start 2022 --end 2022 --source glacier  -> one source, one year

To point this at a different location instead of Gangotri/Bay of Bengal,
edit only the LOCATION_CONFIG block below - nothing else in this file
needs to change. See the comment above that block for how to find a
bounding box for a new place.
"""

import io
import os
import sys
import glob
import ssl
import json
import base64
import datetime
import threading
import urllib.request
import urllib.parse
import requests
from dotenv import load_dotenv
load_dotenv()   # loads GROQ_API_KEY / ANTHROPIC_API_KEY from .env file

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, jsonify, request

from chart import (
    load_all_coverage, select_one_per_year, compute_yoy,
    build_panel1, build_panel2, build_panel3,
    build_panel4, build_panel5, build_panel6,
    build_temp_panel1, build_temp_panel2, build_temp_panel3,
    build_temp_panel4, build_temp_panel5, build_temp_panel6,
    build_sealevel_panel1, build_sealevel_panel2, build_sealevel_panel3,
    build_sealevel_panel4, build_sealevel_panel5, build_sealevel_panel6,
    build_triple_correlation_panel,
    get_panel1_click_data,
    get_temp_panel1_click_data,
    BG, IMAGE_DIR,
)
from pipeline.temp import compute_ocean_temperature_index
from pipeline.sealevel import compute_sea_level_anomaly_index


# LOCATION CONFIG - only block you should need to touch to point this at a
# different glacier/coastline.
#
# To get a bbox for a new place: open gibs.earthdata.nasa.gov (or NASA
# Worldview), find the area, and note bbox = (west_lon, south_lat, east_lon,
# north_lat) in plain decimal degrees (west/south negative if western/southern
# hemisphere). Leave a few degrees of margin around the feature so context
# is visible, same as the Himalaya/Bay of Bengal boxes below.
#
# `prefix` becomes the filename prefix (e.g. "gangotri_2020_OCT.jpg") - if you
# change it, rename existing images/ files to match, or start a fresh folder.
# chart.py expects `<prefix>_<year>_<MON>.jpg`. Also check chart.py and
# dashboard.html for hardcoded "Gangotri"/"Bay of Bengal" text, since this
# file doesn't touch those.

TRUE_COLOR_LAYER = "MODIS_Terra_CorrectedReflectance_TrueColor"

LOCATION_CONFIG = {
    "glacier": {
        "layers":  TRUE_COLOR_LAYER,
        "bbox":    (77.0, 29.0, 81.0, 32.0),   # west, south, east, north - wide capture area
        # Precise point for the glacier itself (near Gaumukh) - used only
        # for reverse-geocoding the dashboard's title. The bbox above is
        # deliberately wide for image capture, so its geometric center
        # lands ~55km away from the actual glacier; this is a separate,
        # accurate coordinate for naming purposes.
        "center":  (30.8333, 79.1667),
        # Override tied to a SPECIFIC coordinate - automatically ignored
        # if "center" above is ever changed, so switching to a different
        # glacier only requires editing "center"; you never need to
        # remember to also touch this field. Confirmed OpenStreetMap
        # doesn't have a natural=glacier tag precise enough here for
        # Nominatim to return "Gangotri" - it only returns the containing
        # administrative district ("Bhatwari") - so this covers that
        # specific, real data gap without disabling live geocoding for
        # any future location.
        "display_name_override": {
            "for_center": (30.8333, 79.1667),
            "name": "Gangotri Glacier",
        },
        "size":    (2400, 1800),
        "out_dir": "images",
        "prefix":  "gangotri",
    },
    "bay": {
        # Base true-color layer UNDER the SST overlay, composited by GIBS
        # so land/clouds stay natural color and only ocean gets the red tint.
        "layers":  f"{TRUE_COLOR_LAYER},MODIS_Terra_L2_Sea_Surface_Temp_Day",
        "bbox":    (72.0, 3.0, 100.0, 25.0),
        "size":    (2400, 1900),
        "out_dir": "sea level images",
        "prefix":  "bay",
    },
}

GIBS_WMS_BASE   = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
START_YEAR      = 2010
END_YEAR        = 2025
PREFERRED_MONTH = 10  # October, matches existing files' month
MONTH_ABBR = ["JAN","FEB","MAR","APR","MAY","JUN",
              "JUL","AUG","SEP","OCT","NOV","DEC"]

SEA_LEVEL_DIR = LOCATION_CONFIG["bay"]["out_dir"]

try:
    from PIL import Image
    import numpy as np
    _CAN_CHECK_CONTENT = True
except ImportError:
    _CAN_CHECK_CONTENT = False
    print("Warning: pillow/numpy not installed — can't verify downloaded "
          "images aren't blank. Run 'pip install pillow numpy' for that check.")

try:
    import certifi
    _SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CONTEXT = None
    print("Warning: certifi not installed — run 'pip install certifi' if you "
          "hit SSL certificate errors (common on macOS/conda setups).")


# GIBS fetch functions (from fetch_gibs_images.py)
def fetch_gibs_image(layers, bbox, size, date_str, out_path):
    """One GIBS WMS GetMap request (multi-layer composite if `layers`
    contains commas). No auth needed. Returns True on success."""
    west, south, east, north = bbox
    width, height = size
    params = {
        "service": "WMS", "request": "GetMap", "version": "1.1.1",
        "layers": layers, "styles": "", "format": "image/jpeg",
        "srs": "EPSG:4326", "bbox": f"{west},{south},{east},{north}",
        "width": str(width), "height": str(height), "time": date_str,
    }
    url = GIBS_WMS_BASE + "?" + urllib.parse.urlencode(params)

    try:
        with urllib.request.urlopen(url, timeout=30, context=_SSL_CONTEXT) as resp:
            data = resp.read()
    except Exception as e:
        print(f"  -> request failed: {e}")
        return False

    if len(data) < 5000:
        print(f"  -> suspiciously small response ({len(data)} bytes), "
              f"likely no data for this date/layer")
        return False

    if _CAN_CHECK_CONTENT:
        try:
            arr = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
            if arr.mean() < 3 and arr.std() < 3:
                print(f"  -> image is blank/black (mean={arr.mean():.1f}) "
                      f"— likely no data for this date, or wrong layer name")
                return False
        except Exception:
            pass

    with open(out_path, "wb") as f:
        f.write(data)
    return True


def resolve_date(year):
    """Falls back to a safely-past date if the preferred month hasn't
    happened yet this year (GIBS returns blank tiles for future dates
    instead of an error)."""
    target = datetime.date(year, PREFERRED_MONTH, 15)
    today  = datetime.date.today()

    if target > today:
        fallback = today - datetime.timedelta(days=10)
        print(f"{year}: month {PREFERRED_MONTH:02d} hasn't happened yet "
              f"this year — using {fallback.isoformat()} instead")
        return fallback.isoformat(), MONTH_ABBR[fallback.month - 1]

    return target.isoformat(), MONTH_ABBR[PREFERRED_MONTH - 1]


def _bbox_meta_path(out_dir):
    return os.path.join(out_dir, ".last_bbox.json")


def _load_last_bbox(out_dir):
    path = _bbox_meta_path(out_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        return tuple(data["bbox"])
    except (json.JSONDecodeError, KeyError, OSError):
        return None


def _save_last_bbox(out_dir, bbox):
    with open(_bbox_meta_path(out_dir), "w") as f:
        json.dump({"bbox": list(bbox)}, f)


def fetch_all_years(start_year=START_YEAR, end_year=END_YEAR, sources=None, max_workers=4):
    """Fetches one image per year for each source. Skips years that
    already have a local file, unless the configured bbox has changed
    since those files were fetched - in that case they're treated as
    stale (wrong area) and overwritten automatically. So changing
    coordinates alone is enough to get new images; you don't have to
    remember to also change `prefix` to avoid stale data being reused
    under the new location's name.

    Runs requests concurrently (bounded by max_workers) instead of one
    at a time - a full 2010-2026 backfill across both sources is ~34
    network requests, which is noticeably slow sequentially but only a
    few seconds in parallel. Ends with an explicit summary (fetched,
    skipped, overwritten, failed) so a silently-missing year is
    immediately visible instead of buried in scrolling output.
    """
    import concurrent.futures

    sources = sources or list(LOCATION_CONFIG.keys())
    for key in sources:
        os.makedirs(LOCATION_CONFIG[key]["out_dir"], exist_ok=True)

    # For each source, check whether the configured bbox has changed
    # since the last fetch - if so, every existing image for that
    # source is stale (captured a different area) and must be refetched,
    # regardless of the per-year skip-if-exists check below.
    bbox_changed = {}
    for key in sources:
        cfg = LOCATION_CONFIG[key]
        last_bbox = _load_last_bbox(cfg["out_dir"])
        bbox_changed[key] = last_bbox is not None and last_bbox != tuple(cfg["bbox"])
        if bbox_changed[key]:
            print(f"[{key}] bbox changed since last fetch "
                  f"({last_bbox} -> {tuple(cfg['bbox'])}) — "
                  f"existing images will be overwritten.")

    # Build the full list of (year, source) jobs that actually need fetching.
    jobs = []
    skipped = []
    overwriting = []
    for year in range(start_year, end_year + 1):
        date_str, month_str = resolve_date(year)
        for key in sources:
            cfg = LOCATION_CONFIG[key]
            existing = glob.glob(os.path.join(cfg["out_dir"], f"{cfg['prefix']}_{year}_*.jpg"))
            out_path = os.path.join(cfg["out_dir"], f"{cfg['prefix']}_{year}_{month_str}.jpg")

            if existing and not bbox_changed[key]:
                skipped.append((year, key, existing[0]))
                continue

            if existing and bbox_changed[key]:
                # Stale image from the old area - remove it so the new
                # fetch isn't left alongside a leftover wrong-area file
                # under a slightly different month suffix.
                for old_file in existing:
                    os.remove(old_file)
                overwriting.append((year, key, existing[0]))

            jobs.append((year, key, date_str, out_path, cfg))

    if not jobs:
        print(f"Nothing to fetch — all {len(skipped)} year/source combos "
              f"in {start_year}-{end_year} already exist.")
        for key in sources:
            _save_last_bbox(LOCATION_CONFIG[key]["out_dir"], LOCATION_CONFIG[key]["bbox"])
        return

    print(f"Fetching {len(jobs)} year/source combo(s) "
          f"({max_workers} at a time)...")

    def _run_job(job):
        year, key, date_str, out_path, cfg = job
        print(f"  {year} {key}: requesting {date_str} -> {out_path}")
        ok = fetch_gibs_image(cfg["layers"], cfg["bbox"], cfg["size"], date_str, out_path)

        if ok:
            return (year, key, out_path, True)

        # Exact date had no usable image (cloud cover, satellite gap,
        # etc.) - try a few nearby dates before giving up. A single
        # cloudy day doesn't mean the whole month has no clear imagery.
        base_date = datetime.date.fromisoformat(date_str)
        for offset in (-5, 5, -10, 10):
            retry_date = base_date + datetime.timedelta(days=offset)
            retry_date_str = retry_date.isoformat()
            print(f"    {year} {key}: retrying with nearby date {retry_date_str}...")
            ok = fetch_gibs_image(cfg["layers"], cfg["bbox"], cfg["size"], retry_date_str, out_path)
            if ok:
                print(f"    {year} {key}: succeeded with {retry_date_str} "
                      f"({offset:+d} days from preferred)")
                return (year, key, out_path, True)

        return (year, key, out_path, False)

    fetched, failed = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for year, key, out_path, ok in pool.map(_run_job, jobs):
            (fetched if ok else failed).append((year, key, out_path))

    print(f"\n── Fetch summary ({start_year}-{end_year}) ──")
    print(f"  Fetched:  {len(fetched)}")
    print(f"  Skipped (already existed, same area): {len(skipped)}")
    if overwriting:
        print(f"  Overwritten (bbox changed, old images replaced): {len(overwriting)}")
    if failed:
        print(f"  FAILED:   {len(failed)}  <-- check these:")
        for year, key, out_path in failed:
            print(f"    {year} {key}: no usable image returned (see request "
                  f"log above for the specific reason — small/blank response, "
                  f"or a request error)")
    else:
        print("  Failed:   0")

    # Record the bbox actually used, per source, so the next run can tell
    # whether the area changed again.
    for key in sources:
        _save_last_bbox(LOCATION_CONFIG[key]["out_dir"], LOCATION_CONFIG[key]["bbox"])

    print("Done. chart.py needs no changes — filenames match convention.")


# Flask app (unchanged behavior from app.py)
app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

_cache       = {}
_panel_cache = {}
_new_image_detected = False
_known_images = None  # set once on first check_for_new_images() call


def _regenerate_resnet_results_async():
    # Runs off-thread since ResNet inference over the full glacier image set
    # takes a few seconds - shouldn't block the request that triggered it.
    def _run():
        try:
            from pipeline.resnet_model import MODEL_PATH
            if not MODEL_PATH.exists():
                print(f"[watcher] Skipping ResNet regeneration - no trained model at {MODEL_PATH} "
                      f"(run train_resnet.py first)")
                return
            import generate_resnet_results
            generate_resnet_results.main()
            print("[watcher] ResNet classification results regenerated.")
        except Exception as e:
            print(f"[watcher] ResNet regeneration failed: {e}")
    threading.Thread(target=_run, daemon=True).start()


def check_for_new_images():
    """Diffs the image dirs against the last-seen set. Runs on the request
    thread (piggybacking on the frontend's 5s /status poll) instead of a
    background watcher - watchdog's Observer never fired once this app's
    server loop was actually running, and PollingObserver didn't fare any
    better, so no background thread here can be trusted to stay alive."""
    global _new_image_detected, _known_images

    current = set(glob.glob(os.path.join(IMAGE_DIR, "*.jpg"))) | \
              set(glob.glob(os.path.join(SEA_LEVEL_DIR, "*.jpg")))

    if _known_images is None:
        _known_images = current  # first call: baseline, not "new"
        return

    new_files = current - _known_images
    _known_images = current
    if not new_files:
        return

    for path in sorted(new_files):
        print(f"\n[watcher] New image detected: {path}")
    _cache.clear()
    _panel_cache.clear()
    _new_image_detected = True

    # Only glacier photos feed the ResNet classifier - a new bay/sea level
    # image doesn't change any GLACIER/NOT_GLACIER prediction.
    if any(p.startswith(IMAGE_DIR) for p in new_files):
        _regenerate_resnet_results_async()


@app.after_request
def add_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return response


def get_coverage_data():
    if 'primary' not in _cache:
        rows                  = load_all_coverage()
        primary, _            = select_one_per_year(rows)
        _cache['primary']     = primary
        _cache['diffs']       = compute_yoy(primary)
        _cache['computed_at'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    return _cache


def get_temp_data():
    if 'temp_results' not in _cache:
        paths = sorted(glob.glob(os.path.join(SEA_LEVEL_DIR, "bay_*.jpg")))
        _cache['temp_results'] = [compute_ocean_temperature_index(p) for p in paths]
    return _cache['temp_results']


def get_sealevel_data():
    if 'sealevel_results' not in _cache:
        paths = sorted(glob.glob(os.path.join(SEA_LEVEL_DIR, "bay_*.jpg")))
        _cache['sealevel_results'] = [compute_sea_level_anomaly_index(p) for p in paths]
    return _cache['sealevel_results']


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor=BG)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


_location_name_cache = None

@app.route('/location_name')
def location_name():
    glacier_cfg = LOCATION_CONFIG["glacier"]

    # Figure out the CURRENT coordinate first, since the override is only
    # trusted if it was verified for these exact numbers.
    if "center" in glacier_cfg:
        center_lat, center_lon = glacier_cfg["center"]
    else:
        west, south, east, north = glacier_cfg["bbox"]
        center_lat = (south + north) / 2
        center_lon = (west + east) / 2
    current_center = (center_lat, center_lon)

    # Override wins ONLY if it was verified for this exact coordinate -
    # change "center" above and this automatically stops applying, no
    # second edit needed. See the comment on "display_name_override".
    override = glacier_cfg.get("display_name_override")
    if override and override.get("for_center") == current_center:
        return jsonify({'name': override["name"]})

    # Falls back to live reverse geocoding whenever there's no override,
    # or the override was verified for different coordinates than the
    # ones currently configured - e.g. after repointing this at a new,
    # possibly better-mapped location.
    global _location_name_cache
    if _location_name_cache:
        return jsonify({'name': _location_name_cache})


    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": center_lat, "lon": center_lon, "format": "json", "zoom": 14, "accept-language": "en"},
            # Nominatim requires a real User-Agent identifying the app -
            # requests without one are rejected.
            headers={"User-Agent": "glacier-melt-dashboard"},
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
        address = data.get("address", {})
        # Try a few likely fields in order of specificity - glacier/peak
        # names are rare in OSM data, so fall back to the nearest named
        # region if a precise feature name isn't available.
        name = (
            address.get("glacier") or address.get("natural") or
            address.get("hamlet") or address.get("village") or
            address.get("county") or address.get("state") or
            data.get("display_name", "").split(",")[0]
        )
        _location_name_cache = name or "Unknown Location"
    except requests.RequestException as e:
        _location_name_cache = "Unknown Location"
        print(f"[location_name] reverse geocoding failed: {e}")

    return jsonify({'name': _location_name_cache})


@app.route('/available_years')
def available_years():
    # Union across ALL THREE datasets, not just coverage - a year can
    # exist in temperature/sea-level data (fetched independently, from
    # bay images) without a matching glacier image existing yet. Using
    # coverage-only left newer temperature/sea-level years invisible to
    # the year-filter dropdowns even though their charts already show them.
    data = get_coverage_data()
    coverage_years = set(r['year'] for r in data['primary'])

    temp_years = set(
        int(r['image'].split('_')[1])
        for r in get_temp_data() if r['status'] == 'OK'
    )
    sea_years = set(
        int(r['image'].split('_')[1])
        for r in get_sealevel_data() if r['status'] == 'OK'
    )

    years = sorted(coverage_years | temp_years | sea_years)
    return jsonify({'years': years})


@app.route('/coverage_table')
def coverage_table():
    """Full per-year coverage rows (not aggregates) - backs the chatbot's
    get_yearly_coverage_data tool."""
    fy = request.args.get('from_year', type=int)
    ty = request.args.get('to_year',   type=int)

    data = get_coverage_data()
    rows = data['primary']
    if fy or ty:
        rows = [r for r in rows
                if (fy is None or r['year'] >= fy)
                and (ty is None or r['year'] <= ty)]

    return jsonify({
        'years': [
            {
                'year':     r['year'],
                'month':    r['month'],
                'coverage': r['coverage'],
                'cloud':    r['cloud'],
                'label':    r['label'],
            }
            for r in rows
        ]
    })


@app.route('/')
def index():
    # Clear caches on every page load (not just when the watchdog catches
    # a file appearing WHILE the server is running). This makes a plain
    # browser refresh (F5) always reflect whatever is actually on disk -
    # e.g. after `python3 app.py fetch` was run in a separate terminal
    # while this server was already up, or any other out-of-band change.
    _cache.clear()
    _panel_cache.clear()
    data = get_coverage_data()
    return render_template('dashboard.html', computed_at=data['computed_at'])


@app.route('/status')
def status():
    global _new_image_detected
    check_for_new_images()
    new_image           = _new_image_detected
    _new_image_detected = False
    return jsonify({
        'new_image':   new_image,
        'computed_at': _cache.get('computed_at', ''),
    })


@app.route('/panel/<int:n>')
def panel(n):
    fy = request.args.get('from_year', type=int)
    ty = request.args.get('to_year',   type=int)

    cache_key = f'cov_panel_{n}_{fy}_{ty}'
    if cache_key in _panel_cache:
        return jsonify(_panel_cache[cache_key])

    data    = get_coverage_data()
    primary = data['primary']

    if fy or ty:
        primary = [r for r in primary
                   if (fy is None or r['year'] >= fy)
                   and (ty is None or r['year'] <= ty)]

    diffs = compute_yoy(primary)

    makers = {
        1: lambda: build_panel1(ax, primary),
        2: lambda: build_panel2(ax, primary, diffs),
        3: lambda: build_panel3(ax, primary),
        4: lambda: build_panel4(ax, primary),
        5: lambda: build_panel5(ax, primary),
        6: lambda: build_panel6(ax, primary),
    }
    if n not in makers:
        return jsonify({'error': f'Panel {n} does not exist'}), 404

    fig, ax   = plt.subplots(figsize=(13, 3.2))
    fig.patch.set_facecolor(BG)
    table     = makers[n]()
    chart_b64 = fig_to_b64(fig)
    plt.close(fig)
    result = {'chart': chart_b64, 'table': table}
    _panel_cache[cache_key] = result
    return jsonify(result)


@app.route('/temp_panel/<int:n>')
def temp_panel(n):
    fy = request.args.get('from_year', type=int)
    ty = request.args.get('to_year',   type=int)

    cache_key = f'tmp_panel_{n}_{fy}_{ty}'
    if cache_key in _panel_cache:
        return jsonify(_panel_cache[cache_key])

    temp_results = get_temp_data()

    if fy or ty:
        temp_results = [r for r in temp_results
                        if r['status'] == 'OK' and
                        (fy is None or int(r['image'].split('_')[1]) >= fy) and
                        (ty is None or int(r['image'].split('_')[1]) <= ty)]

    makers = {
        1: lambda: build_temp_panel1(ax, temp_results),
        2: lambda: build_temp_panel2(ax, temp_results),
        3: lambda: build_temp_panel3(ax, temp_results),
        4: lambda: build_temp_panel4(ax, temp_results),
        5: lambda: build_temp_panel5(ax, temp_results),
        6: lambda: build_temp_panel6(ax, temp_results),
    }
    if n not in makers:
        return jsonify({'error': f'Temp panel {n} does not exist'}), 404

    fig, ax   = plt.subplots(figsize=(13, 3.2))
    fig.patch.set_facecolor(BG)
    table     = makers[n]()
    chart_b64 = fig_to_b64(fig)
    plt.close(fig)
    result = {'chart': chart_b64, 'table': table}
    _panel_cache[cache_key] = result
    return jsonify(result)


@app.route('/sealevel_panel/<int:n>')
def sealevel_panel(n):
    fy = request.args.get('from_year', type=int)
    ty = request.args.get('to_year',   type=int)

    cache_key = f'sea_panel_{n}_{fy}_{ty}'
    if cache_key in _panel_cache:
        return jsonify(_panel_cache[cache_key])

    sealevel_results = get_sealevel_data()

    if fy or ty:
        sealevel_results = [r for r in sealevel_results
                            if r['status'] == 'OK' and
                            (fy is None or int(r['image'].split('_')[1]) >= fy) and
                            (ty is None or int(r['image'].split('_')[1]) <= ty)]

    makers = {
        1: lambda: build_sealevel_panel1(ax, sealevel_results),
        2: lambda: build_sealevel_panel2(ax, sealevel_results),
        3: lambda: build_sealevel_panel3(ax, sealevel_results),
        4: lambda: build_sealevel_panel4(ax, sealevel_results),
        5: lambda: build_sealevel_panel5(ax, sealevel_results),
        6: lambda: build_sealevel_panel6(ax, sealevel_results),
    }
    if n not in makers:
        return jsonify({'error': f'Sea level panel {n} does not exist'}), 404

    fig, ax   = plt.subplots(figsize=(13, 3.2))
    fig.patch.set_facecolor(BG)
    table     = makers[n]()
    chart_b64 = fig_to_b64(fig)
    plt.close(fig)
    result = {'chart': chart_b64, 'table': table}
    _panel_cache[cache_key] = result
    return jsonify(result)


@app.route('/triple_correlation')
def triple_correlation():
    fy = request.args.get('from_year', type=int)
    ty = request.args.get('to_year',   type=int)

    cache_key = f'triple_corr_{fy}_{ty}'
    if cache_key in _panel_cache:
        return jsonify(_panel_cache[cache_key])

    data             = get_coverage_data()
    temp_results     = get_temp_data()
    sealevel_results = get_sealevel_data()
    primary          = data['primary']

    if fy or ty:
        primary          = [r for r in primary
                            if (fy is None or r['year'] >= fy)
                            and (ty is None or r['year'] <= ty)]
        temp_results     = [r for r in temp_results
                            if r['status'] == 'OK' and
                            (fy is None or int(r['image'].split('_')[1]) >= fy) and
                            (ty is None or int(r['image'].split('_')[1]) <= ty)]
        sealevel_results = [r for r in sealevel_results
                            if r['status'] == 'OK' and
                            (fy is None or int(r['image'].split('_')[1]) >= fy) and
                            (ty is None or int(r['image'].split('_')[1]) <= ty)]

    fig, ax          = plt.subplots(figsize=(13, 3.8))
    fig.patch.set_facecolor(BG)
    r_ct, r_cs, r_ts, table = build_triple_correlation_panel(
        ax, primary, temp_results, sealevel_results)
    chart_b64 = fig_to_b64(fig)
    plt.close(fig)
    result = {'chart': chart_b64, 'table': table}
    _panel_cache[cache_key] = result
    return jsonify(result)


@app.route('/panel1_click_data')
def panel1_click_data():
    data = get_coverage_data()
    return jsonify(get_panel1_click_data(data['primary']))


@app.route('/all_years_click_data')
def all_years_click_data():
    data    = get_coverage_data()
    primary = data['primary']
    result  = {}
    for r in primary:
        result[str(r['year'])] = {
            'path':     r['path'],
            'label':    r['label'],
            'coverage': r['coverage'],
            'cloud':    r['cloud'],
            'month':    r['month'],
            'type':     'glacier',
        }
    return jsonify(result)


@app.route('/temp_panel1_click_data')
def temp_panel1_click_data():
    temp_results = get_temp_data()
    return jsonify(get_temp_panel1_click_data(temp_results))


@app.route('/sealevel_panel1_click_data')
def sealevel_panel1_click_data():
    temp_results = get_temp_data()
    data = get_temp_panel1_click_data(temp_results)
    for yr in data:
        data[yr]['type'] = 'sea_level'
    return jsonify(data)


@app.route('/resnet_results')
def resnet_results():
    path = os.path.join(os.path.dirname(__file__), 'results', 'resnet_classifications.json')
    if not os.path.exists(path):
        return jsonify({'results': [], 'error': 'Run generate_resnet_results.py first'})
    with open(path) as f:
        return jsonify({'results': json.load(f)})


@app.route('/satellite_image/<path:image_path>')
def satellite_image(image_path):
    full_path = os.path.join(os.path.dirname(__file__), image_path)
    if not os.path.exists(full_path):
        return jsonify({'error': 'Image not found'}), 404
    with open(full_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    return jsonify({'image': b64})


@app.route('/ai_key')
def ai_key():
    groq_key = os.environ.get('GROQ_API_KEY', '')
    anth_key  = os.environ.get('ANTHROPIC_API_KEY', '')
    if groq_key:
        return jsonify({'key': groq_key, 'provider': 'groq', 'configured': True})
    elif anth_key:
        return jsonify({'key': anth_key, 'provider': 'anthropic', 'configured': True})
    return jsonify({'key': '', 'provider': '', 'configured': False})


@app.route('/ai_insights')
def ai_insights():
    fy = request.args.get('from_year', type=int)
    ty = request.args.get('to_year',   type=int)

    data             = get_coverage_data()
    temp_results     = get_temp_data()
    sealevel_results = get_sealevel_data()
    primary          = data['primary']

    if fy or ty:
        primary          = [r for r in primary
                            if (fy is None or r['year'] >= fy)
                            and (ty is None or r['year'] <= ty)]
        temp_results     = [r for r in temp_results
                            if r['status'] == 'OK' and
                            (fy is None or int(r['image'].split('_')[1]) >= fy) and
                            (ty is None or int(r['image'].split('_')[1]) <= ty)]
        sealevel_results = [r for r in sealevel_results
                            if r['status'] == 'OK' and
                            (fy is None or int(r['image'].split('_')[1]) >= fy) and
                            (ty is None or int(r['image'].split('_')[1]) <= ty)]

    clean = [r for r in primary if r['label'] == 'CLEAN']
    cy    = [r['year']     for r in clean]
    cc    = [r['coverage'] for r in clean]

    if len(cy) < 1:
        return jsonify({'error': 'No CLEAN-labeled coverage data in this year range '
                                  '(the year(s) requested may be CLOUDY/EXCLUDED).'}), 200

    import numpy as np
    z  = np.polyfit(cy, cc, 1) if len(cy) >= 2 else [0, 0]

    tok = [r for r in temp_results if r['status'] == 'OK']
    ty_ = [int(r['image'].split('_')[1]) for r in tok]
    ti  = [r['temperature_index'] for r in tok]
    tz  = np.polyfit(ty_, ti, 1) if len(ty_) >= 2 else [0, 0]

    sok = [r for r in sealevel_results if r['status'] == 'OK']
    sy  = [int(r['image'].split('_')[1]) for r in sok]
    si  = [r['ssha_index'] for r in sok]
    sz  = np.polyfit(sy, si, 1) if len(sy) >= 2 else [0, 0]

    common  = sorted(set(cy) & set(ty_) & set(sy))
    cov_c   = [cc[cy.index(y)] for y in common]
    tmp_c   = [ti[ty_.index(y)] for y in common]
    sea_c   = [si[sy.index(y)] for y in common]
    r_ct    = float(np.corrcoef(cov_c, tmp_c)[0,1]) if len(common) >= 2 else 0
    r_cs    = float(np.corrcoef(cov_c, sea_c)[0,1]) if len(common) >= 2 else 0
    r_ts    = float(np.corrcoef(tmp_c, sea_c)[0,1]) if len(common) >= 2 else 0

    melt_yr = int(-z[1]/z[0]) if z[0] < 0 else None

    return jsonify({
        'computed_at': data['computed_at'],
        'coverage': {
            'first_year':    cy[0],  'first_value':  round(cc[0], 2),
            'last_year':     cy[-1], 'last_value':   round(cc[-1], 2),
            'trend_per_yr':  round(float(z[0]), 3),
            'total_change':  round(cc[-1] - cc[0], 2),
            'clean_years':   len(cy),
            'min_year':      cy[cc.index(min(cc))], 'min_value': round(min(cc), 2),
            'max_year':      cy[cc.index(max(cc))], 'max_value': round(max(cc), 2),
            'melt_year':     melt_yr,
        },
        'temperature': {
            'first_year':    ty_[0],  'first_value':  round(ti[0], 2),
            'last_year':     ty_[-1], 'last_value':   round(ti[-1], 2),
            'trend_per_yr':  round(float(tz[0]), 3),
            'total_change':  round(ti[-1] - ti[0], 2),
            'min_year':      ty_[ti.index(min(ti))], 'min_value': round(min(ti), 2),
            'max_year':      ty_[ti.index(max(ti))], 'max_value': round(max(ti), 2),
        },
        'sealevel': {
            'first_year':    sy[0],  'first_value':  round(si[0], 4),
            'last_year':     sy[-1], 'last_value':   round(si[-1], 4),
            'trend_per_yr':  round(float(sz[0]), 4),
            'total_change':  round(si[-1] - si[0], 4),
            'min_year':      sy[si.index(min(si))], 'min_value': round(min(si), 4),
            'max_year':      sy[si.index(max(si))], 'max_value': round(max(si), 4),
        },
        'correlation': {
            'r_coverage_temperature': round(r_ct, 3),
            'r_coverage_sealevel':    round(r_cs, 3),
            'r_temperature_sealevel': round(r_ts, 3),
            'common_years':           len(common),
            'strongest_pair':         'Coverage-Temperature' if abs(r_ct) >= abs(r_cs) else 'Coverage-Sea Level',
        }
    })


# CLI dispatcher
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Glacier dashboard: serve or fetch")
    sub = parser.add_subparsers(dest="mode")

    serve_p = sub.add_parser("serve", help="Start the Flask dashboard (default)")

    fetch_p = sub.add_parser("fetch", help="Fetch GIBS satellite images")
    fetch_p.add_argument("--start", type=int, default=START_YEAR)
    fetch_p.add_argument("--end", type=int, default=END_YEAR)
    fetch_p.add_argument("--source", choices=list(LOCATION_CONFIG.keys()), default=None)

    args = parser.parse_args()

    if args.mode == "fetch":
        if args.start > args.end:
            parser.error(f"--start ({args.start}) can't be after --end ({args.end})")
        fetch_all_years(start_year=args.start, end_year=args.end,
                         sources=[args.source] if args.source else None)
        return

    # default: serve
    # Auto-fetch any years in START_YEAR..END_YEAR that don't have images
    # yet - this is what makes "edit END_YEAR, restart the server" work
    # end to end without a separate manual `fetch` command. fetch_all_years
    # already skips years that exist, so this is always safe/idempotent
    # and fast on restarts where nothing changed.
    #
    # Guarded by WERKZEUG_RUN_MAIN: with debug=True, Flask's reloader
    # spawns a child process to actually serve, and that CHILD is what
    # persists and re-executes itself on every subsequent auto-reload
    # (e.g. every time you save this file while the server is running).
    # The one-time parent process only exists for the very first cold
    # start and never runs again afterward. So the check has to run when
    # WERKZEUG_RUN_MAIN == 'true' (the child) - checking for the parent
    # instead means this would only ever fire once, on the very first
    # `python3 app.py`, and silently never again on any later auto-reload,
    # even though the terminal shows "Restarting with watchdog" each time.
    if not app.debug or os.environ.get('WERKZEUG_RUN_MAIN') == 'true':
        print(f"[startup] Checking for missing years ({START_YEAR}-{END_YEAR})...")
        fetch_all_years(START_YEAR, END_YEAR)

    app.run(debug=True, host='0.0.0.0', port=8081)


if __name__ == '__main__':
    main()
