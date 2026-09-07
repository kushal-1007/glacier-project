import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os
import glob
import json
from collections import defaultdict, Counter
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit
from pipeline.coverage import compute_glacier_coverage

IMAGE_DIR      = "images"
CLOUD_FLAG_PCT = 30.0
RESULTS_DIR    = "results"
RESNET_RESULTS_PATH   = os.path.join(RESULTS_DIR, "resnet_classifications.json")
RESNET_CONFIDENCE_MIN = 0.90  # below this, a year is demoted out of CLEAN even if RGB/cloud checks passed

BG     = '#0d1117'
AX_BG  = '#161b22'
GRID   = '#21262d'
BORDER = '#30363d'
TEXT   = '#e6edf3'
MUTED  = '#8b949e'
BLUE   = '#58a6ff'
RED    = '#f85149'
GREEN  = '#3fb950'
ORANGE = '#f97316'
PURPLE = '#bc8cff'
TEAL   = '#39d353'


def load_resnet_confidence():
    """year -> ResNet confidence. Returns {} if results don't exist yet
    (model not trained), which makes the quality filter below a no-op."""
    if not os.path.exists(RESNET_RESULTS_PATH):
        return {}
    with open(RESNET_RESULTS_PATH) as f:
        rows = json.load(f)
    return {r['year']: r['confidence'] for r in rows}


# Step 1
def load_all_coverage(image_dir=IMAGE_DIR):
    pattern = os.path.join(image_dir, "gangotri_*.jpg")
    paths   = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No gangotri images found in {image_dir}/")
    rows = []
    for path in paths:
        parts  = os.path.basename(path).replace('.jpg', '').split('_')
        result = compute_glacier_coverage(path, cloud_threshold=100)
        rows.append({
            'year':     int(parts[1]),
            'month':    parts[2],
            'coverage': result['glacier_coverage_pct'],
            'cloud':    result['cloud_pct'],
            'cloudy':   result['cloud_pct'] > CLOUD_FLAG_PCT,
            'path':     path,
        })
    return rows


# Step 2
def select_one_per_year(rows):
    month_counts   = Counter(r['month'] for r in rows)
    standard_month = month_counts.most_common(1)[0][0]
    by_year = defaultdict(list)
    for r in rows:
        by_year[r['year']].append(r)
    resnet_confidence = load_resnet_confidence()
    primary = []
    for year in sorted(by_year.keys()):
        candidates = sorted(by_year[year],
            key=lambda r: (r['cloud'], r['month'] != standard_month))
        chosen = dict(candidates[0])
        chosen['had_multiple'] = len(candidates) > 1
        chosen['rejected']     = [c for c in candidates if c['path'] != chosen['path']]
        if chosen['cloudy']:                     chosen['label'] = 'CLOUDY'
        elif chosen['month'] != standard_month:  chosen['label'] = 'BACKUP'
        else:                                    chosen['label'] = 'CLEAN'
        chosen['resnet_confidence'] = resnet_confidence.get(year)
        primary.append(chosen)
    clean_coverages = [r['coverage'] for r in primary
                       if r['label'] == 'CLEAN' and r['coverage'] is not None]
    if len(clean_coverages) >= 4:
        low_cutoff = np.median(clean_coverages) - 2 * np.std(clean_coverages)
        for r in primary:
            if r['label'] == 'CLEAN' and r['coverage'] is not None \
                    and r['coverage'] < low_cutoff:
                r['label'] = 'SHADOW'
    # A "CLEAN" image the classifier itself is unsure about (haze, glare)
    # gets demoted too, same effect as CLOUDY/SHADOW - keeps it out of any
    # downstream trend/correlation calc, since those all filter on 'CLEAN'.
    for r in primary:
        conf = r['resnet_confidence']
        if r['label'] == 'CLEAN' and conf is not None and conf < RESNET_CONFIDENCE_MIN:
            r['label'] = 'LOW_CONF'
    return primary, standard_month


# Step 3
def compute_yoy(primary):
    diffs = []
    for i in range(1, len(primary)):
        prev   = primary[i - 1]
        curr   = primary[i]
        change = round(curr['coverage'] - prev['coverage'], 2)
        diffs.append({
            'from_year':     prev['year'],
            'to_year':       curr['year'],
            'from_coverage': prev['coverage'],
            'to_coverage':   curr['coverage'],
            'from_label':    prev['label'],
            'to_label':      curr['label'],
            'change':        change,
            'direction':     'decrease' if change < 0 else 'increase',
            'reliable':      prev['label'] == 'CLEAN' and curr['label'] == 'CLEAN',
        })
    return diffs


def print_yoy_table(diffs):
    print("\n=== YEAR-OVER-YEAR GLACIER COVERAGE CHANGE ===\n")
    print(f"{'Period':<14} {'From%':>8} {'To%':>8} {'Change%':>10} {'Direction':>12}")
    print("-" * 56)
    for d in diffs:
        sign    = "▼" if d['change'] < 0 else "▲"
        warning = "  ⚠ unreliable" if not d['reliable'] else ""
        print(f"{d['from_year']}→{d['to_year']:<6} "
              f"{d['from_coverage']:>7.2f}% "
              f"{d['to_coverage']:>7.2f}% "
              f"{d['change']:>+9.2f}% "
              f"  {sign} {d['direction']}{warning}")


# Shared helpers
def r_squared(y_actual, y_predicted):
    ss_res = np.sum((np.array(y_actual) - np.array(y_predicted)) ** 2)
    ss_tot = np.sum((np.array(y_actual) - np.mean(y_actual)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0


def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor(AX_BG)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
    ax.grid(True, color=GRID, linestyle='--', alpha=0.6)


# Coverage panel builders
def build_panel1(ax, primary):
    years    = [r['year']     for r in primary]
    coverage = [r['coverage'] for r in primary]
    clean_y  = [r['year']     for r in primary if r['label'] == 'CLEAN']
    clean_c  = [r['coverage'] for r in primary if r['label'] == 'CLEAN']

    ax.plot(years, coverage, color=BLUE, linewidth=1.8, alpha=0.8, zorder=2)
    for r in primary:
        ax.scatter(r['year'], r['coverage'],
                   color=BLUE if r['label'] == 'CLEAN' else ORANGE,
                   marker='o' if r['label'] == 'CLEAN' else 'D',
                   s=50, zorder=3)

    z = None
    if len(clean_y) >= 2:
        z  = np.polyfit(clean_y, clean_c, 1)
        p  = np.poly1d(z)
        xl = np.linspace(min(years), max(years), 200)
        ax.plot(xl, p(xl), '--', color=RED, linewidth=1.5, alpha=0.8,
                label=f'Trend {z[0]:+.2f}%/yr')
        ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)

    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=7)
    style_ax(ax, 'Panel 1 — Coverage Over Time', 'Year', 'Coverage (%)')

    table = []
    if z is not None:
        table = [
            ('Trend rate',   f'{z[0]:+.2f}%/yr',
             'Rate of glacier coverage change per year'),
            ('First year',   f'{years[0]}  →  {coverage[0]:.2f}%',
             'Baseline coverage'),
            ('Last year',    f'{years[-1]}  →  {coverage[-1]:.2f}%',
             'Most recent coverage'),
            ('Total change', f'{coverage[-1] - coverage[0]:+.2f}%',
             'Net change first to last year'),
            ('Clean years',  str(len(clean_y)),
             'Years with reliable CLEAN images'),
            ('Anomalous',    str(len(primary) - len(clean_y)),
             'SHADOW / BACKUP / CLOUDY / LOW_CONF years'),
        ]
    return table


def build_panel2(ax, primary, diffs):
    yoy_labels  = [f"{d['from_year']}→{str(d['to_year'])[2:]}" for d in diffs]
    yoy_changes = [d['change'] for d in diffs]
    yoy_colors  = ['#444441' if not d['reliable']
                   else (RED if d['change'] < 0 else GREEN) for d in diffs]

    bars = ax.bar(range(len(yoy_labels)), yoy_changes,
                  color=yoy_colors, edgecolor=BORDER, linewidth=0.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(yoy_labels)))
    ax.set_xticklabels(yoy_labels, rotation=45, ha='right', fontsize=7)
    for bar, val in zip(bars, yoy_changes):
        ypos = bar.get_height() + 0.2 if val >= 0 else bar.get_height() - 1.5
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f'{val:+.1f}', ha='center', fontsize=6.5, color=TEXT)
    style_ax(ax, 'Panel 2 — Year-over-Year Change', 'Period', 'Change (%)')

    reliable = [d for d in diffs if d['reliable']]
    table = []
    if reliable:
        biggest_drop = min(reliable, key=lambda d: d['change'])
        biggest_gain = max(reliable, key=lambda d: d['change'])
        table = [
            ('Biggest drop',
             f"{biggest_drop['from_year']}→{biggest_drop['to_year']}  {biggest_drop['change']:+.2f}%",
             'Largest single-year coverage loss'),
            ('Biggest gain',
             f"{biggest_gain['from_year']}→{biggest_gain['to_year']}  {biggest_gain['change']:+.2f}%",
             'Largest single-year coverage gain'),
            ('Avg change/yr',
             f'{np.mean([d["change"] for d in reliable]):+.2f}%',
             'Mean YOY change (reliable years only)'),
            ('Decline years',
             str(sum(1 for d in reliable if d['change'] < 0)),
             'Years with coverage decrease'),
            ('Growth years',
             str(sum(1 for d in reliable if d['change'] >= 0)),
             'Years with coverage increase'),
            ('Unreliable',
             str(len(diffs) - len(reliable)),
             'Transitions involving anomalous years'),
        ]
    return table


def build_panel3(ax, primary):
    years    = [r['year']     for r in primary]
    coverage = [r['coverage'] for r in primary]
    labels   = [r['label']    for r in primary]

    ax.plot(years, coverage, color=BLUE, linewidth=1.2, alpha=0.4,
            label='Raw coverage')

    rolling_years, rolling_avg, rolling_clean = [], [], []
    for i in range(1, len(years) - 1):
        rolling_years.append(years[i])
        rolling_avg.append(np.mean([coverage[i-1], coverage[i], coverage[i+1]]))
        rolling_clean.append(
            all(l == 'CLEAN' for l in [labels[i-1], labels[i], labels[i+1]]))

    for i in range(len(rolling_years)):
        ax.scatter(rolling_years[i], rolling_avg[i],
                   color=TEAL if rolling_clean[i] else ORANGE, s=55, zorder=4)
        ax.text(rolling_years[i], rolling_avg[i] + 0.8,
                f'{rolling_avg[i]:.1f}', ha='center', fontsize=6.5,
                color=TEAL if rolling_clean[i] else ORANGE, zorder=5)
    if len(rolling_years) >= 2:
        ax.plot(rolling_years, rolling_avg, color=TEAL, linewidth=2,
                alpha=0.85, label='3-yr rolling avg')

    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=7)
    style_ax(ax, 'Panel 3 — 3-Year Rolling Average', 'Year', 'Coverage (%)')

    table = []
    if rolling_avg:
        table = [
            ('Smoothed range',
             f'{min(rolling_avg):.2f}% – {max(rolling_avg):.2f}%',
             'Min to max of rolling average'),
            ('Smoothed min year',
             str(rolling_years[rolling_avg.index(min(rolling_avg))]),
             'Year with lowest smoothed coverage'),
            ('Smoothed max year',
             str(rolling_years[rolling_avg.index(max(rolling_avg))]),
             'Year with highest smoothed coverage'),
            ('Clean windows',    str(sum(rolling_clean)),
             'Windows where all 3 years are CLEAN'),
            ('Mixed windows',    str(sum(not c for c in rolling_clean)),
             'Windows with at least one anomalous year'),
            ('Overall direction',
             'Declining' if rolling_avg[-1] < rolling_avg[0] else 'Rising',
             'Smoothed trend direction'),
        ]
    return table


def build_panel4(ax, primary):
    clean_y = [r['year']     for r in primary if r['label'] == 'CLEAN']
    clean_c = [r['coverage'] for r in primary if r['label'] == 'CLEAN']
    table   = []

    if len(clean_y) < 3:
        return table

    cy   = np.array(clean_y)
    cc   = np.array(clean_c)
    y0   = cy[0]
    cy_n = cy - y0

    x_hist_n   = np.linspace(0, cy_n[-1], 300)
    x_future_n = np.linspace(cy_n[-1], 2100 - y0, 300)
    x_hist     = x_hist_n + y0
    x_future   = x_future_n + y0

    z1       = np.polyfit(cy_n, cc, 1)
    p1       = np.poly1d(z1)
    r2_1     = r_squared(cc, p1(cy_n))
    melt_lin = None
    if z1[0] < 0:
        melt_lin = int(-z1[1] / z1[0]) + y0
        if melt_lin > 2200: melt_lin = None
    y_lin_future = np.clip(p1(x_future_n), 0, None)

    def sine_trend(t, A, T, phi, C, slope):
        return A * np.sin(2 * np.pi * t / T + phi) + C + slope * t

    melt_sine=None; y_sine_hist=None; y_sine_future=None
    r2_sine=None;   sine_params=None
    try:
        popt, _ = curve_fit(sine_trend, cy_n, cc,
            p0=[(cc.max() - cc.min()) / 2, 6.0, 0.0, cc.mean(), z1[0]],
            maxfev=10000,
            bounds=([0, 2, -np.pi, 10, -5], [30, 20, np.pi, 60, 5]))
        sine_params   = popt
        y_sine_hist   = sine_trend(x_hist_n, *popt)
        y_sine_future = np.clip(sine_trend(x_future_n, *popt), 0, None)
        r2_sine       = r_squared(cc, sine_trend(cy_n, *popt))
        A, T, phi, C, slope_s = popt
        if slope_s < 0:
            scan_n = np.linspace(cy_n[-1], 2200 - y0, 50000)
            zc     = np.where(sine_trend(scan_n, *popt) <= 0)[0]
            if len(zc): melt_sine = int(scan_n[zc[0]]) + y0
    except Exception:
        pass

    cs    = CubicSpline(cy_n, cc)
    y_cs  = cs(x_hist_n)
    r2_cs = r_squared(cc, cs(cy_n))

    ax.scatter(cy, cc, color=BLUE, s=55, zorder=5, label='Observed (clean)')
    ax.plot(x_future, y_lin_future, color=RED, linewidth=1.8,
            linestyle='--', alpha=0.85,
            label=f'Linear  R²={r2_1:.2f}'
                  + (f'  →~{melt_lin}' if melt_lin else '  →no melt'))
    if y_sine_hist is not None:
        ax.plot(x_hist,   y_sine_hist,   color=ORANGE, linewidth=1.8,
                linestyle='-',  alpha=0.85)
        ax.plot(x_future, y_sine_future, color=ORANGE, linewidth=1.8,
                linestyle='--', alpha=0.85,
                label=f'Sine+trend  R²={r2_sine:.2f}'
                      + (f'  →~{melt_sine}' if melt_sine else '  →no melt'))
        if melt_sine:
            ax.axvline(melt_sine, color=ORANGE, linewidth=1,
                       linestyle=':', alpha=0.8)
            ax.text(melt_sine + 1, max(cc) * 0.75, f'Sine ~{melt_sine}',
                    color=ORANGE, fontsize=7.5, fontweight='bold')
    ax.plot(x_hist, y_cs, color=TEAL, linewidth=1.8, linestyle='-', alpha=0.85,
            label=f'CubicSpline R²={r2_cs:.2f}  (historical only)')
    if melt_lin:
        ax.axvline(melt_lin, color=RED, linewidth=1, linestyle=':', alpha=0.7)
        ax.text(melt_lin + 1, max(cc) * 0.9, f'Lin ~{melt_lin}',
                color=RED, fontsize=7.5, fontweight='bold')
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylim(bottom=-2, top=max(cc) * 1.2)
    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, 'Panel 4 — Melt Projection (Model Comparison)',
             'Year', 'Coverage (%)')

    A, T, phi, C, slope_s = sine_params if sine_params is not None else (None,) * 5
    melt_vals = [x for x in [melt_lin, melt_sine] if x]

    print("\n=== PANEL 4 — MODEL COMPARISON ===")
    print(f"  Linear      R²={r2_1:.3f}   melt → "
          f"{'~' + str(melt_lin) if melt_lin else 'not projected (trend not negative)'}")
    if r2_sine is not None:
        print(f"  Sine+trend  R²={r2_sine:.3f}   melt → "
              f"{'~' + str(melt_sine) if melt_sine else 'not projected (slope +ve)'}")
        print(f"    └─ amplitude={A:.1f}%  period={T:.1f}yrs  "
              f"long-term slope={slope_s:+.3f}%/yr")
    print(f"  CubicSpline R²={r2_cs:.3f}   (interpolation only)")

    table = [
        ('Linear R²',         f'{r2_1:.3f}',
         'How well the straight line fits (0-1)'),
        ('Linear melt year',  f'~{melt_lin}' if melt_lin else 'N/A (trend positive)',
         'Year coverage reaches 0% at linear rate'),
        ('Sine+trend R²',     f'{r2_sine:.3f}' if r2_sine else 'N/A',
         'How well sine+trend fits'),
        ('Sine melt year',    f'~{melt_sine}' if melt_sine else 'N/A (slope positive)',
         'Year coverage reaches 0% per sine model'),
        ('Oscillation period',f'{T:.1f} yrs' if T else 'N/A',
         'Years per full glacier coverage cycle'),
        ('Long-term slope',   f'{slope_s:+.3f}%/yr' if slope_s else 'N/A',
         'Underlying drift rate inside the sine model'),
        ('Projected range',
         f'{min(melt_vals)}-{max(melt_vals)}' if melt_vals else 'Cannot project',
         'Range of melt year estimates across models'),
        ('Note', 'Coverage only',
         'Final projection will add temperature + sea level signals'),
    ]
    return table


def build_panel5(ax, primary):
    clean_vals = [r['coverage'] for r in primary if r['label'] == 'CLEAN']
    other_vals = [r['coverage'] for r in primary if r['label'] != 'CLEAN']

    n_c, bins_c, patches_c = ax.hist(clean_vals, bins=7, color=BLUE,
                                          alpha=0.75, edgecolor=BORDER,
                                          label=f'Clean ({len(clean_vals)} yrs)')
    for patch, count in zip(patches_c, n_c):
        if count > 0:
            ax.text(patch.get_x() + patch.get_width() / 2,
                    patch.get_height() + 0.05,
                    str(int(count)), ha='center', fontsize=8,
                    color=TEXT, fontweight='bold')
    if other_vals:
        ax.hist(other_vals, bins=4, color=ORANGE, alpha=0.75,
                edgecolor=BORDER, label=f'Anomalous ({len(other_vals)} yrs)')
    mean_v   = np.mean(clean_vals)
    median_v = np.median(clean_vals)
    std_v    = np.std(clean_vals)
    ax.axvline(mean_v,   color=RED,   linewidth=1.5, linestyle='--',
               label=f'Mean {mean_v:.1f}%')
    ax.axvline(median_v, color=GREEN, linewidth=1.5, linestyle=':',
               label=f'Median {median_v:.1f}%')
    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, 'Panel 5 — Coverage Distribution', 'Coverage (%)', 'Count')

    skew = ('Right-skewed' if mean_v > median_v + 1
            else 'Left-skewed' if mean_v < median_v - 1
            else 'Roughly symmetric')
    return [
        ('Mean (clean)',    f'{mean_v:.2f}%',
         'Average coverage across clean years'),
        ('Median (clean)',  f'{median_v:.2f}%',
         'Middle value — less affected by outliers'),
        ('Std deviation',   f'{std_v:.2f}%',
         'How spread out the values are'),
        ('Min coverage',    f'{min(clean_vals):.2f}%', 'Lowest clean year'),
        ('Max coverage',    f'{max(clean_vals):.2f}%', 'Highest clean year'),
        ('Range',           f'{max(clean_vals) - min(clean_vals):.2f}%',
         'Spread between min and max'),
        ('Distribution',    skew, 'Shape of the histogram'),
        ('Anomalous years', str(len(other_vals)),
         'Years excluded from clean distribution'),
    ]


def build_panel6(ax, primary):
    years    = [r['year']     for r in primary]
    coverage = [r['coverage'] for r in primary]
    baseline = coverage[0]
    cum_loss = [baseline - c for c in coverage]

    bars_p6 = ax.bar(years, cum_loss,
                     color=[RED if v >= 0 else GREEN for v in cum_loss],
                     edgecolor=BORDER, linewidth=0.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for bar, val in zip(bars_p6, cum_loss):
        ypos = bar.get_height() + 0.3 if val >= 0 else bar.get_height() - 1.2
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f'{val:+.1f}%', ha='center', fontsize=6, color=TEXT)
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=7)
    ax.legend(handles=[
        mpatches.Patch(color=RED,   label='Below baseline (loss)'),
        mpatches.Patch(color=GREEN, label='Above baseline (gain)'),
    ], facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, f'Panel 6 — Cumulative Loss Since {years[0]}',
             'Year', f'Change from {years[0]} baseline (%)')

    worst_idx = cum_loss.index(max(cum_loss))
    best_idx  = cum_loss.index(min(cum_loss))
    return [
        ('Baseline coverage',
         f'{baseline:.2f}%  ({years[0]})', 'Coverage in the first year'),
        ('Current coverage',
         f'{coverage[-1]:.2f}%  ({years[-1]})', 'Most recent year coverage'),
        ('Total change',      f'{cum_loss[-1]:+.2f}%',
         'Net loss vs baseline (positive = loss)'),
        ('Worst year',
         f'{years[worst_idx]}  ({cum_loss[worst_idx]:+.2f}% from baseline)',
         'Year furthest below baseline'),
        ('Best year',
         f'{years[best_idx]}  ({cum_loss[best_idx]:+.2f}% from baseline)',
         'Year closest to or above baseline'),
        ('Years below baseline',
         str(sum(1 for v in cum_loss if v > 0)),
         'Years where coverage was below starting point'),
        ('Years above baseline',
         str(sum(1 for v in cum_loss if v <= 0)),
         'Years where coverage exceeded starting point'),
    ]


# Temperature panel builders
# Same pattern as coverage panels but take temp_results from temp.py.
# temp_results = list of dicts from compute_ocean_temperature_index()

def _temp_years_indices(temp_results):
    ok = [r for r in temp_results if r['status'] == 'OK']
    years   = [int(r['image'].split('_')[1]) for r in ok]
    indices = [r['temperature_index'] for r in ok]
    return years, indices


def build_temp_panel1(ax, temp_results):
    years, indices = _temp_years_indices(temp_results)

    ax.plot(years, indices, color=ORANGE, linewidth=1.8, alpha=0.8, zorder=2)
    ax.scatter(years, indices, color=ORANGE, s=50, zorder=3)

    z = None
    if len(years) >= 2:
        z  = np.polyfit(years, indices, 1)
        p  = np.poly1d(z)
        xl = np.linspace(min(years), max(years), 200)
        ax.plot(xl, p(xl), '--', color=RED, linewidth=1.5, alpha=0.8,
                label=f'Trend {z[0]:+.3f}/yr')
        ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)

    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=7)
    style_ax(ax, 'Panel 1 — Ocean Temperature Index Over Time',
             'Year', 'Temperature Index (0-100)')

    table = []
    if z is not None:
        table = [
            ('Trend rate',   f'{z[0]:+.3f}/yr',
             'Rate of temperature index change per year'),
            ('First year',   f'{years[0]}  →  {indices[0]:.2f}',
             'Temperature index in first year'),
            ('Last year',    f'{years[-1]}  →  {indices[-1]:.2f}',
             'Most recent temperature index'),
            ('Total change', f'{indices[-1] - indices[0]:+.2f}',
             'Net change from first to last year'),
            ('Highest',
             f'{max(indices):.2f}  ({years[indices.index(max(indices))]})',
             'Warmest ocean year'),
            ('Lowest',
             f'{min(indices):.2f}  ({years[indices.index(min(indices))]})',
             'Coolest ocean year'),
        ]
    return table


def build_temp_panel2(ax, temp_results):
    years, indices = _temp_years_indices(temp_results)

    labels  = [f"{years[i]}→{str(years[i+1])[2:]}" for i in range(len(years)-1)]
    changes = [round(indices[i+1] - indices[i], 2) for i in range(len(indices)-1)]

    bars = ax.bar(range(len(labels)), changes,
                  color=[GREEN if c >= 0 else BLUE for c in changes],
                  edgecolor=BORDER, linewidth=0.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    for bar, val in zip(bars, changes):
        ypos = bar.get_height() + 0.3 if val >= 0 else bar.get_height() - 1.5
        ax.text(bar.get_x() + bar.get_width()/2, ypos,
                f'{val:+.1f}', ha='center', fontsize=6.5, color=TEXT)
    ax.legend(handles=[
        mpatches.Patch(color=GREEN, label='Temperature increase'),
        mpatches.Patch(color=BLUE,  label='Temperature decrease'),
    ], facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, 'Panel 2 — Year-over-Year Temperature Change',
             'Period', 'Change in Index')

    biggest_rise = max(range(len(changes)), key=lambda i: changes[i])
    biggest_drop = min(range(len(changes)), key=lambda i: changes[i])
    return [
        ('Biggest rise',
         f"{labels[biggest_rise]}  {changes[biggest_rise]:+.2f}",
         'Largest single-year temperature increase'),
        ('Biggest drop',
         f"{labels[biggest_drop]}  {changes[biggest_drop]:+.2f}",
         'Largest single-year temperature decrease'),
        ('Avg change/yr',   f'{np.mean(changes):+.2f}',
         'Mean year-over-year temperature change'),
        ('Warming years',
         str(sum(1 for c in changes if c >= 0)),
         'Years where temperature index increased'),
        ('Cooling years',
         str(sum(1 for c in changes if c < 0)),
         'Years where temperature index decreased'),
    ]


def build_temp_panel3(ax, temp_results):
    years, indices = _temp_years_indices(temp_results)

    ax.plot(years, indices, color=ORANGE, linewidth=1.2,
            alpha=0.4, label='Raw index')

    rolling_years, rolling_avg = [], []
    for i in range(1, len(years) - 1):
        rolling_years.append(years[i])
        rolling_avg.append(np.mean([indices[i-1], indices[i], indices[i+1]]))

    if len(rolling_years) >= 2:
        ax.scatter(rolling_years, rolling_avg, color=TEAL, s=55, zorder=4)
        for ry, rv in zip(rolling_years, rolling_avg):
            ax.text(ry, rv + 0.8, f'{rv:.1f}', ha='center',
                    fontsize=6.5, color=TEAL, zorder=5)
        ax.plot(rolling_years, rolling_avg, color=TEAL, linewidth=2,
                alpha=0.85, label='3-yr rolling avg')

    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=7)
    style_ax(ax, 'Panel 3 — 3-Year Rolling Average Temperature',
             'Year', 'Temperature Index (0-100)')

    table = []
    if rolling_avg:
        table = [
            ('Smoothed range',
             f'{min(rolling_avg):.2f} - {max(rolling_avg):.2f}',
             'Min to max of rolling average'),
            ('Smoothed min year',
             str(rolling_years[rolling_avg.index(min(rolling_avg))]),
             'Year with lowest smoothed temperature'),
            ('Smoothed max year',
             str(rolling_years[rolling_avg.index(max(rolling_avg))]),
             'Year with highest smoothed temperature'),
            ('Overall direction',
             'Warming' if rolling_avg[-1] > rolling_avg[0] else 'Cooling',
             'Smoothed trend direction'),
        ]
    return table


def build_temp_panel4(ax, temp_results):
    years, indices = _temp_years_indices(temp_results)

    cy   = np.array(years)
    cc   = np.array(indices)
    y0   = cy[0]
    cy_n = cy - y0

    x_future_n = np.linspace(cy_n[-1], 2100 - y0, 300)
    x_future   = x_future_n + y0

    z1   = np.polyfit(cy_n, cc, 1)
    p1   = np.poly1d(z1)
    r2_1 = r_squared(cc, p1(cy_n))

    y_future  = np.clip(p1(x_future_n), 0, 100)
    residuals = cc - p1(cy_n)
    std_res   = np.std(residuals)
    conf_band = std_res * np.sqrt(np.clip(1 + x_future_n / len(cy_n), 0, None))

    ax.scatter(cy, cc, color=ORANGE, s=55, zorder=5, label='Observed')
    ax.fill_between(x_future,
                    np.clip(y_future - conf_band, 0, 100),
                    np.clip(y_future + conf_band, 0, 100),
                    color=ORANGE, alpha=0.15, label='Uncertainty band')
    ax.plot(x_future, y_future, color=RED, linewidth=1.8, linestyle='--',
            alpha=0.85, label=f'Linear  R²={r2_1:.2f}  {z1[0]:+.3f}/yr')
    ax.set_ylim(bottom=0, top=100)
    ax.axhline(50, color=MUTED, linewidth=0.8, linestyle=':', alpha=0.5)
    ax.text(x_future[-1] - 5, 51, 'Mid (50)', color=MUTED, fontsize=7)
    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, 'Panel 4 — Temperature Projection',
             'Year', 'Temperature Index (0-100)')

    projected_2050 = round(float(np.clip(p1(2050 - y0), 0, 100)), 2)
    projected_2100 = round(float(np.clip(p1(2100 - y0), 0, 100)), 2)
    return [
        ('Trend rate',      f'{z1[0]:+.3f}/yr',
         'Rate of temperature index change per year'),
        ('R²',              f'{r2_1:.3f}',
         'How well the linear fit matches the data'),
        ('Direction',
         'Warming' if z1[0] > 0 else 'Cooling',
         'Overall temperature trend direction'),
        ('Projected 2050',  str(projected_2050),
         'Estimated temperature index in 2050'),
        ('Projected 2100',  str(projected_2100),
         'Estimated temperature index in 2100'),
        ('Current index',   f'{cc[-1]:.2f}  ({cy[-1]})',
         'Most recent temperature index value'),
    ]


def build_temp_panel5(ax, temp_results):
    years, indices = _temp_years_indices(temp_results)

    mean_v   = np.mean(indices)
    median_v = np.median(indices)
    std_v    = np.std(indices)

    n_arr, bins_arr, patches = ax.hist(indices, bins=7, color=ORANGE,
                                          alpha=0.75, edgecolor=BORDER,
                                          label=f'{len(indices)} years')
    for patch, count in zip(patches, n_arr):
        if count > 0:
            ax.text(patch.get_x() + patch.get_width() / 2,
                    patch.get_height() + 0.05,
                    str(int(count)), ha='center', fontsize=8,
                    color=TEXT, fontweight='bold')
    ax.axvline(mean_v,   color=RED,   linewidth=1.5, linestyle='--',
               label=f'Mean {mean_v:.1f}')
    ax.axvline(median_v, color=GREEN, linewidth=1.5, linestyle=':',
               label=f'Median {median_v:.1f}')
    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, 'Panel 5 — Temperature Distribution',
             'Temperature Index (0-100)', 'Count')

    skew = ('Right-skewed' if mean_v > median_v + 1
            else 'Left-skewed' if mean_v < median_v - 1
            else 'Roughly symmetric')
    return [
        ('Mean',          f'{mean_v:.2f}',
         'Average temperature index across all years'),
        ('Median',        f'{median_v:.2f}',
         'Middle value — less affected by outliers'),
        ('Std deviation', f'{std_v:.2f}',
         'How spread out the values are'),
        ('Min',           f'{min(indices):.2f}',
         'Coolest ocean year index'),
        ('Max',           f'{max(indices):.2f}',
         'Warmest ocean year index'),
        ('Range',         f'{max(indices) - min(indices):.2f}',
         'Spread between coolest and warmest'),
        ('Distribution',  skew, 'Shape of the histogram'),
    ]


def build_temp_panel6(ax, temp_results):
    years, indices = _temp_years_indices(temp_results)
    baseline = indices[0]
    cum_chg  = [round(v - baseline, 2) for v in indices]

    bars_tp6 = ax.bar(years, cum_chg,
                      color=[RED if v >= 0 else BLUE for v in cum_chg],
                      edgecolor=BORDER, linewidth=0.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for bar, val in zip(bars_tp6, cum_chg):
        ypos = bar.get_height() + 0.3 if val >= 0 else bar.get_height() - 1.2
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f'{val:+.1f}', ha='center', fontsize=6, color=TEXT)
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=7)
    ax.legend(handles=[
        mpatches.Patch(color=RED,  label='Above baseline (warmer)'),
        mpatches.Patch(color=BLUE, label='Below baseline (cooler)'),
    ], facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, f'Panel 6 — Cumulative Temperature Change Since {years[0]}',
             'Year', f'Change from {years[0]} baseline')

    worst_idx = cum_chg.index(max(cum_chg))
    best_idx  = cum_chg.index(min(cum_chg))
    return [
        ('Baseline index',
         f'{baseline:.2f}  ({years[0]})',
         'Temperature index in the first year'),
        ('Current index',
         f'{indices[-1]:.2f}  ({years[-1]})',
         'Most recent temperature index'),
        ('Total change',     f'{cum_chg[-1]:+.2f}',
         'Net change vs baseline (positive = warmer)'),
        ('Warmest vs baseline',
         f'{years[worst_idx]}  ({cum_chg[worst_idx]:+.2f})',
         'Year furthest above baseline'),
        ('Coolest vs baseline',
         f'{years[best_idx]}  ({cum_chg[best_idx]:+.2f})',
         'Year furthest below baseline'),
        ('Years above baseline',
         str(sum(1 for v in cum_chg if v > 0)),
         'Years warmer than the starting year'),
        ('Years below baseline',
         str(sum(1 for v in cum_chg if v <= 0)),
         'Years cooler than the starting year'),
    ]


# Correlation panel
def build_correlation_panel(ax, primary, temp_results):
    """
    Change 1 — Dual-axis line chart: glacier coverage (blue, left axis)
    vs ocean temperature index (orange, right axis) on the same year axis.
    Uses ALL years for coverage (not just CLEAN) so both lines have the
    same number of points. Anomalous years shown as diamonds.
    Returns (pearson_r, table).
    """
    cov_ok     = [(r['year'], r['coverage'], r['label']) for r in primary]
    cov_years  = [y for y, _, _ in cov_ok]
    cov_vals   = [v for _, v, _ in cov_ok]
    cov_labels = [l for _, _, l in cov_ok]

    temp_ok    = [r for r in temp_results if r['status'] == 'OK']
    temp_years = [int(r['image'].split('_')[1]) for r in temp_ok]
    temp_vals  = [r['temperature_index'] for r in temp_ok]

    common_years = sorted(set(cov_years) & set(temp_years))
    cov_common   = [cov_vals[cov_years.index(y)]  for y in common_years]
    temp_common  = [temp_vals[temp_years.index(y)] for y in common_years]

    # Pearson r on CLEAN years only - anomalous years (SHADOW/BACKUP)
    # have distorted coverage values and would corrupt the correlation.
    clean_indices = [i for i, y in enumerate(common_years)
                     if cov_labels[cov_years.index(y)] == 'CLEAN']
    cov_clean  = [cov_common[i]  for i in clean_indices]
    temp_clean = [temp_common[i] for i in clean_indices]
    r_val = float(np.corrcoef(cov_clean, temp_clean)[0, 1])

    ax2 = ax.twinx()

    # Draw coverage line - mark anomalous years as diamonds
    ax.plot(common_years, cov_common, color=BLUE, linewidth=2,
            zorder=2, label='Glacier Coverage (%)')
    for i, (yr, val) in enumerate(zip(common_years, cov_common)):
        is_clean = cov_labels[cov_years.index(yr)] == 'CLEAN'
        ax.scatter(yr, val,
                   color=BLUE, marker='o' if is_clean else 'D',
                   s=40 if is_clean else 50, zorder=4)
    line1 = ax.plot([], [], color=BLUE, marker='o', markersize=5,
                    label='Glacier Coverage (%)')[0]
    ax.set_ylabel('Glacier Coverage (%)', color=BLUE, fontsize=9)
    ax.tick_params(axis='y', colors=BLUE, labelsize=8)
    ax.set_ylim(0, max(cov_common) * 1.3)

    # Coverage values always above the dot, with fixed offset
    for yr, val in zip(common_years, cov_common):
        ax.text(yr, val + max(cov_common) * 0.06,
                f'{val:.1f}', ha='center', va='bottom',
                fontsize=6, color=BLUE, zorder=5,
                bbox=dict(boxstyle='round,pad=0.1', facecolor=AX_BG,
                          edgecolor='none', alpha=0.7))

    line2, = ax2.plot(common_years, temp_common, color=ORANGE, linewidth=2,
                      marker='s', markersize=5, zorder=3, label='Ocean Temp Index')
    ax2.set_ylabel('Ocean Temperature Index', color=ORANGE, fontsize=9)
    ax2.tick_params(axis='y', colors=ORANGE, labelsize=8)
    ax2.set_ylim(0, max(temp_common) * 1.3)
    for spine in ax2.spines.values():
        spine.set_edgecolor(BORDER)

    # Temperature values always below the dot, with fixed offset
    for yr, val in zip(common_years, temp_common):
        ax2.text(yr, val - max(temp_common) * 0.08,
                 f'{val:.1f}', ha='center', va='top',
                 fontsize=6, color=ORANGE, zorder=5,
                 bbox=dict(boxstyle='round,pad=0.1', facecolor=AX_BG,
                           edgecolor='none', alpha=0.7))

    strength  = ('Strong'    if abs(r_val) > 0.7 else
                 'Moderate' if abs(r_val) > 0.4 else 'Weak')
    direction = 'positive' if r_val > 0 else 'negative'
    ax.text(0.5, 0.97,
            f'Pearson r = {r_val:.3f}  ({strength} {direction} correlation, CLEAN years only)',
            transform=ax.transAxes, ha='center', va='top', fontsize=9, color=TEXT,
            bbox=dict(boxstyle='round,pad=0.3', facecolor=AX_BG,
                      edgecolor=BORDER, alpha=0.9))

    ax.set_xticks(common_years)
    ax.set_xticklabels(common_years, rotation=45, ha='right', fontsize=7)
    ax.set_xlabel('Year', color=MUTED, fontsize=9)
    ax.legend([line1, line2], ['Glacier Coverage (%)', 'Ocean Temp Index'],
              facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT,
              fontsize=8, loc='lower left')
    style_ax(ax, 'Correlation — Glacier Coverage vs Ocean Temperature',
             'Year', 'Glacier Coverage (%)')

    interp = ('No clear linear relationship between ocean temperature and glacier coverage.'
              if abs(r_val) < 0.2 else
              'Weak positive: warmer ocean slightly associated with higher coverage.' if r_val > 0
              else 'Weak negative: warmer ocean slightly associated with lower coverage.')

    table = [
        ('Pearson r',      f'{r_val:.3f}  ({len(cov_clean)} clean years)',
         '+1=perfect positive, -1=perfect negative, 0=no correlation'),
        ('Strength',       f'{strength} {direction}',
         'Interpretation of the r value magnitude'),
        ('Common years',   str(len(common_years)),
         'Years with data in both glacier and temperature datasets'),
        ('Coverage range', f'{min(cov_common):.1f}% – {max(cov_common):.1f}%',
         'Glacier coverage range across common years'),
        ('Temp range',     f'{min(temp_common):.1f} – {max(temp_common):.1f}',
         'Temperature index range across common years'),
        ('Interpretation', interp, ''),
        ('Note',
         'Process 9 adds sea level signal for full analysis',
         'Final correlation uses all three signals'),
    ]
    return r_val, table


def get_panel1_click_data(primary):
    """
    Returns year-to-image-path mapping for glacier Panel 1 click events.
    """
    return {
        str(r['year']): {
            'path':     r['path'],
            'label':    r['label'],
            'coverage': r['coverage'],
            'cloud':    r['cloud'],
            'month':    r['month'],
            'type':     'glacier',
        }
        for r in primary
    }


def get_temp_panel1_click_data(temp_results):
    """
    Returns year-to-image-path mapping for temperature Panel 1 click events.
    Same pattern as get_panel1_click_data but for Bay of Bengal images.
    """
    result = {}
    for r in temp_results:
        if r['status'] == 'OK':
            fname = os.path.basename(r['image'])
            parts = fname.replace('.jpg', '').split('_')
            year  = parts[1]
            result[year] = {
                'path':              r['image'],
                'temperature_index': r['temperature_index'],
                'mean_R':            r['mean_R'],
                'ocean_pixels':      r['ocean_pixels'],
                'month':             parts[2],
                'type':              'bay_of_bengal',
            }
    return result



# Sea level anomaly panel builders
# Same pattern as temperature panels.
# sealevel_results = list of dicts from compute_sea_level_anomaly_index()

def _sealevel_years_indices(sealevel_results):
    ok = [r for r in sealevel_results if r['status'] == 'OK']
    years   = [int(r['image'].split('_')[1]) for r in ok]
    indices = [r['ssha_index'] for r in ok]
    return years, indices


def build_sealevel_panel1(ax, sealevel_results):
    """Panel 1 - SSHA index over time with trend line."""
    years, indices = _sealevel_years_indices(sealevel_results)

    ax.plot(years, indices, color=TEAL, linewidth=1.8, alpha=0.8, zorder=2)
    ax.scatter(years, indices, color=TEAL, s=50, zorder=3)

    z = None
    if len(years) >= 2:
        z  = np.polyfit(years, indices, 1)
        p  = np.poly1d(z)
        xl = np.linspace(min(years), max(years), 200)
        ax.plot(xl, p(xl), '--', color=RED, linewidth=1.5, alpha=0.8,
                label=f'Trend {z[0]:+.4f}/yr')
        ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)

    for yr, val in zip(years, indices):
        ax.text(yr, val + max(indices) * 0.06,
                f'{val:.3f}', ha='center', fontsize=6, color=TEAL, zorder=5)

    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=7)
    style_ax(ax, 'Panel 1 — Sea Level Anomaly Index Over Time',
             'Year', 'SSHA Index (%)')

    table = []
    if z is not None:
        table = [
            ('Trend rate',   f'{z[0]:+.4f}/yr',
             'Rate of SSHA index change per year'),
            ('First year',   f'{years[0]}  →  {indices[0]:.4f}%',
             'SSHA index in first year'),
            ('Last year',    f'{years[-1]}  →  {indices[-1]:.4f}%',
             'Most recent SSHA index'),
            ('Total change', f'{indices[-1] - indices[0]:+.4f}%',
             'Net change from first to last year'),
            ('Highest',
             f'{max(indices):.4f}%  ({years[indices.index(max(indices))]})',
             'Year with most elevated sea surface'),
            ('Lowest',
             f'{min(indices):.4f}%  ({years[indices.index(min(indices))]})',
             'Year with least sea level anomaly'),
        ]
    return table


def build_sealevel_panel2(ax, sealevel_results):
    """Panel 2 - Year-over-year SSHA change."""
    years, indices = _sealevel_years_indices(sealevel_results)

    labels  = [f'{years[i]}→{str(years[i+1])[2:]}' for i in range(len(years)-1)]
    changes = [round(indices[i+1] - indices[i], 4) for i in range(len(indices)-1)]

    bars = ax.bar(range(len(labels)), changes,
                  color=[GREEN if c >= 0 else RED for c in changes],
                  edgecolor=BORDER, linewidth=0.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    for bar, val in zip(bars, changes):
        ypos = bar.get_height() + 0.02 if val >= 0 else bar.get_height() - 0.12
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f'{val:+.3f}', ha='center', fontsize=6.5, color=TEXT)
    ax.legend(handles=[
        mpatches.Patch(color=GREEN, label='SSHA increase'),
        mpatches.Patch(color=RED,   label='SSHA decrease'),
    ], facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, 'Panel 2 — Year-over-Year SSHA Change',
             'Period', 'Change in Index')

    biggest_rise = max(range(len(changes)), key=lambda i: changes[i])
    biggest_drop = min(range(len(changes)), key=lambda i: changes[i])
    return [
        ('Biggest rise',
         f'{labels[biggest_rise]}  {changes[biggest_rise]:+.4f}%',
         'Largest single-year SSHA increase'),
        ('Biggest drop',
         f'{labels[biggest_drop]}  {changes[biggest_drop]:+.4f}%',
         'Largest single-year SSHA decrease'),
        ('Avg change/yr', f'{np.mean(changes):+.4f}',
         'Mean year-over-year SSHA change'),
        ('Rising years',
         str(sum(1 for c in changes if c >= 0)),
         'Years where SSHA index increased'),
        ('Falling years',
         str(sum(1 for c in changes if c < 0)),
         'Years where SSHA index decreased'),
    ]


def build_sealevel_panel3(ax, sealevel_results):
    """Panel 3 - 3-year rolling average SSHA."""
    years, indices = _sealevel_years_indices(sealevel_results)

    ax.plot(years, indices, color=TEAL, linewidth=1.2,
            alpha=0.4, label='Raw index')

    rolling_years, rolling_avg = [], []
    for i in range(1, len(years) - 1):
        rolling_years.append(years[i])
        rolling_avg.append(np.mean([indices[i-1], indices[i], indices[i+1]]))

    if len(rolling_years) >= 2:
        ax.scatter(rolling_years, rolling_avg, color=GREEN, s=55, zorder=4)
        for ry, rv in zip(rolling_years, rolling_avg):
            ax.text(ry, rv + max(rolling_avg) * 0.06, f'{rv:.3f}',
                    ha='center', fontsize=6, color=GREEN, zorder=5)
        ax.plot(rolling_years, rolling_avg, color=GREEN, linewidth=2,
                alpha=0.85, label='3-yr rolling avg')

    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=7)
    style_ax(ax, 'Panel 3 — 3-Year Rolling Average SSHA',
             'Year', 'SSHA Index (%)')

    table = []
    if rolling_avg:
        table = [
            ('Smoothed range',
             f'{min(rolling_avg):.4f}% – {max(rolling_avg):.4f}%',
             'Min to max of rolling average'),
            ('Smoothed min year',
             str(rolling_years[rolling_avg.index(min(rolling_avg))]),
             'Year with lowest smoothed SSHA'),
            ('Smoothed max year',
             str(rolling_years[rolling_avg.index(max(rolling_avg))]),
             'Year with highest smoothed SSHA'),
            ('Overall direction',
             'Rising' if rolling_avg[-1] > rolling_avg[0] else 'Falling',
             'Smoothed trend direction'),
        ]
    return table


def build_sealevel_panel4(ax, sealevel_results):
    """Panel 4 - Linear SSHA projection."""
    years, indices = _sealevel_years_indices(sealevel_results)

    cy   = np.array(years)
    cc   = np.array(indices)
    y0   = cy[0]
    cy_n = cy - y0

    x_future_n = np.linspace(cy_n[-1], 2100 - y0, 300)
    x_future   = x_future_n + y0

    z1   = np.polyfit(cy_n, cc, 1)
    p1   = np.poly1d(z1)
    r2_1 = r_squared(cc, p1(cy_n))

    y_future  = np.clip(p1(x_future_n), 0, None)
    residuals = cc - p1(cy_n)
    std_res   = np.std(residuals)
    conf_band = std_res * np.sqrt(np.clip(1 + x_future_n / len(cy_n), 0, None))

    ax.scatter(cy, cc, color=TEAL, s=55, zorder=5, label='Observed')
    ax.fill_between(x_future,
                    np.clip(y_future - conf_band, 0, None),
                    y_future + conf_band,
                    color=TEAL, alpha=0.15, label='Uncertainty band')
    ax.plot(x_future, y_future, color=RED, linewidth=1.8, linestyle='--',
            alpha=0.85, label=f'Linear  R²={r2_1:.2f}  {z1[0]:+.4f}/yr')
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, 'Panel 4 — SSHA Index Projection',
             'Year', 'SSHA Index (%)')

    projected_2050 = round(float(np.clip(p1(2050 - y0), 0, None)), 4)
    projected_2100 = round(float(np.clip(p1(2100 - y0), 0, None)), 4)
    direction      = 'Rising' if z1[0] > 0 else 'Falling'
    return [
        ('Trend rate',      f'{z1[0]:+.4f}/yr',
         'Rate of SSHA index change per year'),
        ('R²',              f'{r2_1:.3f}',
         'How well the linear fit matches the data'),
        ('Direction',       direction,
         'Overall SSHA trend direction'),
        ('Projected 2050',  f'{projected_2050:.4f}%',
         'Estimated SSHA index in 2050'),
        ('Projected 2100',  f'{projected_2100:.4f}%',
         'Estimated SSHA index in 2100'),
        ('Current index',   f'{cc[-1]:.4f}%  ({cy[-1]})',
         'Most recent SSHA index value'),
    ]


def build_sealevel_panel5(ax, sealevel_results):
    """Panel 5 - SSHA index distribution histogram."""
    years, indices = _sealevel_years_indices(sealevel_results)

    mean_v   = np.mean(indices)
    median_v = np.median(indices)
    std_v    = np.std(indices)

    n_arr, bins_arr, patches = ax.hist(indices, bins=7, color=TEAL,
                                        alpha=0.75, edgecolor=BORDER,
                                        label=f'{len(indices)} years')
    for patch, count in zip(patches, n_arr):
        if count > 0:
            ax.text(patch.get_x() + patch.get_width() / 2,
                    patch.get_height() + 0.03,
                    str(int(count)), ha='center', fontsize=8,
                    color=TEXT, fontweight='bold')
    ax.axvline(mean_v,   color=RED,   linewidth=1.5, linestyle='--',
               label=f'Mean {mean_v:.3f}')
    ax.axvline(median_v, color=GREEN, linewidth=1.5, linestyle=':',
               label=f'Median {median_v:.3f}')
    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, 'Panel 5 — SSHA Distribution',
             'SSHA Index (%)', 'Count')

    skew = ('Right-skewed' if mean_v > median_v + 0.1
            else 'Left-skewed' if mean_v < median_v - 0.1
            else 'Roughly symmetric')
    return [
        ('Mean',          f'{mean_v:.4f}%',
         'Average SSHA index across all years'),
        ('Median',        f'{median_v:.4f}%',
         'Middle value — less affected by outliers'),
        ('Std deviation', f'{std_v:.4f}%',
         'How spread out the values are'),
        ('Min',           f'{min(indices):.4f}%', 'Lowest SSHA year'),
        ('Max',           f'{max(indices):.4f}%', 'Highest SSHA year'),
        ('Range',         f'{max(indices) - min(indices):.4f}%',
         'Spread between min and max'),
        ('Distribution',  skew, 'Shape of the histogram'),
    ]


def build_sealevel_panel6(ax, sealevel_results):
    """Panel 6 - Cumulative SSHA change since baseline year."""
    years, indices = _sealevel_years_indices(sealevel_results)
    baseline = indices[0]
    cum_chg  = [round(v - baseline, 4) for v in indices]

    bars_sl = ax.bar(years, cum_chg,
                     color=[RED if v >= 0 else BLUE for v in cum_chg],
                     edgecolor=BORDER, linewidth=0.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for bar, val in zip(bars_sl, cum_chg):
        ypos = bar.get_height() + 0.02 if val >= 0 else bar.get_height() - 0.12
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f'{val:+.3f}', ha='center', fontsize=6, color=TEXT)
    ax.set_xticks(years)
    ax.set_xticklabels(years, rotation=45, ha='right', fontsize=7)
    ax.legend(handles=[
        mpatches.Patch(color=RED,  label='Above baseline (rising)'),
        mpatches.Patch(color=BLUE, label='Below baseline (falling)'),
    ], facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    style_ax(ax, f'Panel 6 — Cumulative SSHA Change Since {years[0]}',
             'Year', f'Change from {years[0]} baseline')

    worst_idx = cum_chg.index(max(cum_chg))
    best_idx  = cum_chg.index(min(cum_chg))
    return [
        ('Baseline index',
         f'{baseline:.4f}%  ({years[0]})',
         'SSHA index in the first year'),
        ('Current index',
         f'{indices[-1]:.4f}%  ({years[-1]})',
         'Most recent SSHA index'),
        ('Total change', f'{cum_chg[-1]:+.4f}%',
         'Net change vs baseline'),
        ('Highest vs baseline',
         f'{years[worst_idx]}  ({cum_chg[worst_idx]:+.4f}%)',
         'Year with most elevated SSHA vs baseline'),
        ('Lowest vs baseline',
         f'{years[best_idx]}  ({cum_chg[best_idx]:+.4f}%)',
         'Year with lowest SSHA vs baseline'),
        ('Years above baseline',
         str(sum(1 for v in cum_chg if v > 0)),
         'Years with higher SSHA than 2010'),
        ('Years below baseline',
         str(sum(1 for v in cum_chg if v <= 0)),
         'Years with lower SSHA than 2010'),
    ]


def build_triple_correlation_panel(ax, primary, temp_results, sealevel_results):
    """
    3-signal correlation chart: glacier coverage, ocean temperature,
    and sea level anomaly index all normalised to 0-1 on a single axis
    so trends and co-movements are directly comparable.

    Returns (r_cov_temp, r_cov_sea, r_temp_sea, table).
    """
    # Gather data
    clean_years = [r['year']     for r in primary if r['label'] == 'CLEAN']
    clean_cov   = [r['coverage'] for r in primary if r['label'] == 'CLEAN']

    temp_ok    = {int(r['image'].split('_')[1]): r['temperature_index']
                  for r in temp_results if r['status'] == 'OK'}
    sea_ok     = {int(r['image'].split('_')[1]): r['ssha_index']
                  for r in sealevel_results if r['status'] == 'OK'}

    # Common years present in all three datasets
    common = sorted(set(clean_years) & set(temp_ok) & set(sea_ok))
    cov    = np.array([clean_cov[clean_years.index(y)] for y in common])
    tmp    = np.array([temp_ok[y]                       for y in common])
    sea    = np.array([sea_ok[y]                        for y in common])

    # Normalise to 0-1
    def norm(arr):
        lo, hi = arr.min(), arr.max()
        return (arr - lo) / (hi - lo) if hi != lo else arr * 0

    cov_n = norm(cov)
    tmp_n = norm(tmp)
    sea_n = norm(sea)

    # Pearson r values (on original data)
    r_ct = float(np.corrcoef(cov,  tmp)[0, 1])
    r_cs = float(np.corrcoef(cov,  sea)[0, 1])
    r_ts = float(np.corrcoef(tmp,  sea)[0, 1])

    # Draw
    # Legend now shows just the signal names - the r-values are already
    # shown clearly in the summary box above the plot, so repeating them
    # here (previously mismatched anyway: coverage's label showed r_cs,
    # temperature's showed r_ct) only added clutter and visual overlap.
    ax.plot(common, cov_n, color=BLUE,   linewidth=2, marker='o',
            markersize=4, zorder=3, label='Glacier Coverage')
    ax.plot(common, tmp_n, color=ORANGE, linewidth=2, marker='s',
            markersize=4, zorder=3, label='Ocean Temperature')
    ax.plot(common, sea_n, color=TEAL,   linewidth=2, marker='^',
            markersize=4, zorder=3, label='Sea Level SSHA')

    # Per-point value labels only add clarity when there are few enough
    # points to actually read - past ~8 points (e.g. the full 2010-2025
    # range with 3 signals) they overlap into unreadable clutter. Past
    # that density, skip them and rely on the markers + click-to-image +
    # table below for exact values.
    show_labels = len(common) <= 8
    if show_labels:
        for i, (yr, cv, tv, sv) in enumerate(zip(common, cov_n, tmp_n, sea_n)):
            offset = 0.07 if i % 2 == 0 else -0.10
            ax.text(yr, cv + offset, f'{cov[i]:.1f}',
                    ha='center', fontsize=6, color=BLUE, zorder=5,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor=AX_BG,
                              edgecolor='none', alpha=0.85))
            ax.text(yr, tv - offset - 0.08, f'{tmp[i]:.1f}',
                    ha='center', fontsize=6, color=ORANGE, zorder=5,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor=AX_BG,
                              edgecolor='none', alpha=0.85))
            ax.text(yr, sv + offset + 0.11, f'{sea[i]:.3f}',
                    ha='center', fontsize=6, color=TEAL, zorder=5,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor=AX_BG,
                              edgecolor='none', alpha=0.85))

    # Correlation summary box - placed ABOVE the axes (not inside the plot
    # area) so it never competes with the legend for the same top corner.
    # bbox_inches='tight' on save means this still renders correctly even
    # though it sits outside the 0-1 axes range.
    ax.text(0.5, 1.14,
            f'Coverage\u2013Temperature r={r_ct:+.3f}    '
            f'Coverage\u2013Sea Level r={r_cs:+.3f}    '
            f'Temperature\u2013Sea Level r={r_ts:+.3f}',
            transform=ax.transAxes, ha='center', va='bottom',
            fontsize=8.5, color=TEXT,
            bbox=dict(boxstyle='round,pad=0.35', facecolor=AX_BG,
                      edgecolor=BORDER, alpha=0.9))

    ax.set_xticks(common)
    ax.set_xticklabels(common, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('Normalised Value (0 = min, 1 = max)', color=MUTED, fontsize=9)
    ax.set_xlabel('Year', color=MUTED, fontsize=9)
    ax.set_ylim(-0.2, 1.2)
    ax.legend(facecolor=AX_BG, edgecolor=BORDER, labelcolor=TEXT,
              fontsize=8, loc='upper right')
    style_ax(ax, '3-Signal Correlation — Coverage, Temperature & Sea Level',
             'Year', 'Normalised Value (0–1)')

    def strength(r):
        return ('Strong' if abs(r) > 0.7 else
                'Moderate' if abs(r) > 0.4 else 'Weak')
    def direction(r): return 'positive' if r > 0 else 'negative'

    table = [
        ('Coverage vs Temperature',
         f'r = {r_ct:+.3f}  ({strength(r_ct)} {direction(r_ct)})',
         'Correlation between glacier size and ocean warmth'),
        ('Coverage vs Sea Level',
         f'r = {r_cs:+.3f}  ({strength(r_cs)} {direction(r_cs)})',
         'Correlation between glacier size and sea level anomaly'),
        ('Temperature vs Sea Level',
         f'r = {r_ts:+.3f}  ({strength(r_ts)} {direction(r_ts)})',
         'Correlation between ocean temperature and sea level'),
        ('Strongest link',
         f'Coverage–Sea Level ({strength(r_cs)})',
         'The pair with the highest absolute correlation'),
        ('Common years',
         str(len(common)),
         'Years with CLEAN glacier + temperature + sea level data'),
        ('Note',
         'All values normalised to 0–1 for visual comparison',
         'Original units: coverage %, temp index 0-100, SSHA %'),
        ('Process 9',
         'Full correlation analysis with lagged signals pending',
         'Final analysis uses time-lagged correlations for all 3 signals'),
    ]
    return r_ct, r_cs, r_ts, table

# Step 5: save PNGs
def save_temp_dashboard(temp_results, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    fig.patch.set_facecolor(BG)
    fig.suptitle('Bay of Bengal — Ocean Temperature Index Dashboard',
                 color=TEXT, fontsize=16, fontweight='bold', y=1.01)
    build_temp_panel1(axes[0, 0], temp_results)
    build_temp_panel2(axes[0, 1], temp_results)
    build_temp_panel3(axes[0, 2], temp_results)
    build_temp_panel4(axes[1, 0], temp_results)
    build_temp_panel5(axes[1, 1], temp_results)
    build_temp_panel6(axes[1, 2], temp_results)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Temperature dashboard saved: {output_path}")


def save_dashboard(primary, diffs, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    fig.patch.set_facecolor(BG)
    fig.suptitle('Gangotri Glacier — Melt Analysis Dashboard',
                 color=TEXT, fontsize=16, fontweight='bold', y=1.01)
    build_panel1(axes[0, 0], primary)
    build_panel2(axes[0, 1], primary, diffs)
    build_panel3(axes[0, 2], primary)
    build_panel4(axes[1, 0], primary)
    build_panel5(axes[1, 1], primary)
    build_panel6(axes[1, 2], primary)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Dashboard saved: {output_path}")


def save_sealevel_dashboard(sealevel_results, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    fig.patch.set_facecolor(BG)
    fig.suptitle('Bay of Bengal — Sea Level Anomaly Index Dashboard',
                 color=TEXT, fontsize=16, fontweight='bold', y=1.01)
    build_sealevel_panel1(axes[0, 0], sealevel_results)
    build_sealevel_panel2(axes[0, 1], sealevel_results)
    build_sealevel_panel3(axes[0, 2], sealevel_results)
    build_sealevel_panel4(axes[1, 0], sealevel_results)
    build_sealevel_panel5(axes[1, 1], sealevel_results)
    build_sealevel_panel6(axes[1, 2], sealevel_results)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Sea level dashboard saved: {output_path}")


def save_coverage_trend(primary, output_path):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    fig.patch.set_facecolor(BG)
    build_panel1(ax, primary)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Chart 1 saved: {output_path}")


def save_yoy_bar(primary, diffs, output_path):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    fig.patch.set_facecolor(BG)
    build_panel2(ax, primary, diffs)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Chart 2 saved: {output_path}")


# Entry point
if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Computing coverage from images...")
    all_rows = load_all_coverage()
    primary, standard_month = select_one_per_year(all_rows)

    print(f"\nStandard month detected: {standard_month}")
    print(f"Selected {len(primary)} primary images (one per year)")
    for r in primary:
        flag = f"[{r['label']}]" if r['label'] != 'CLEAN' else ''
        print(f"  {r['year']} {r['month']}  cloud={r['cloud']:.1f}%  "
              f"coverage={r['coverage']:.2f}%  {flag}")

    diffs = compute_yoy(primary)
    print_yoy_table(diffs)

    save_coverage_trend(primary,   f"{RESULTS_DIR}/chart_coverage_trend.png")
    save_yoy_bar(primary, diffs,   f"{RESULTS_DIR}/chart_yoy_change.png")
    save_dashboard(primary, diffs, f"{RESULTS_DIR}/chart_dashboard.png")

    print("\nComputing ocean temperature index...")
    from pipeline.temp import compute_ocean_temperature_index
    import glob as _glob
    temp_paths   = sorted(_glob.glob(os.path.join("sea level images", "bay_*.jpg")))
    temp_results = [compute_ocean_temperature_index(p) for p in temp_paths]
    for r in temp_results:
        fname = os.path.basename(r['image'])
        print(f"  {fname}  temp_index={r['temperature_index']}  [{r['status']}]")

    save_temp_dashboard(temp_results, f"{RESULTS_DIR}/chart_temp_dashboard.png")

    print("\nComputing sea level anomaly index...")
    from pipeline.sealevel import compute_sea_level_anomaly_index
    sea_paths      = sorted(_glob.glob(os.path.join("sea level images", "bay_*.jpg")))
    sealevel_results = [compute_sea_level_anomaly_index(p) for p in sea_paths]
    for r in sealevel_results:
        fname = os.path.basename(r['image'])
        print(f"  {fname}  ssha_index={r['ssha_index']}  [{r['status']}]")

    save_sealevel_dashboard(sealevel_results, f"{RESULTS_DIR}/chart_sealevel_dashboard.png")

    print("\nDone.")