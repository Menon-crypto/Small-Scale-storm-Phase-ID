# %matplotlib inline
import warnings
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# Style: larger/bold text by default
plt.rcParams.update({
    'axes.titlesize': 16,
    'axes.titleweight': 'bold',
    'axes.labelsize': 14,
    'axes.labelweight': 'bold',
    'legend.fontsize': 13,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13
})

def _style_axes(ax):
    ax.tick_params(axis='both', which='major', length=7, width=1.8)
    ax.tick_params(axis='both', which='minor', length=4, width=1.3)
    for s in ax.spines.values():
        s.set_linewidth(1.6)
    # Make tick labels bold
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight('bold')

# =========================
# Robust loader for your file format (DATE + TIME tokens)
# =========================
def load_al_au_to_sml_smu_from_pipe(filepath, verbose=True):
    df = pd.read_csv(
        filepath, sep=r'\s+', engine='python',
        header=None, names=['DATE','TIME','AL','AU'], dtype=str
    )
    df = df[~df['DATE'].fillna('').str.contains(r'^EPOCH_TIME$', case=False, na=False)]
    df = df.dropna(subset=['DATE','TIME','AL','AU'])

    ts = pd.to_datetime(df['DATE'].str.strip() + ' ' + df['TIME'].str.strip(),
                        format="%d-%m-%Y %H:%M:%S.%f", errors='coerce')
    mask = ts.isna()
    if mask.any():
        ts2 = pd.to_datetime((df.loc[mask, 'DATE'].str.strip() + ' ' + df.loc[mask, 'TIME'].str.strip()),
                             format="%d-%m-%Y %H:%M:%S", errors='coerce')
        ts.loc[mask] = ts2

    df = df.loc[ts.notna()].copy()
    df['timestamp'] = ts[ts.notna()].astype('datetime64[ns]')

    # Treat AL->SML, AU->SMU internally; plotting will display AL/AU names
    df['SML'] = pd.to_numeric(df['AL'], errors='coerce')
    df['SMU'] = pd.to_numeric(df['AU'], errors='coerce')
    df = df.dropna(subset=['SML','SMU'])

    df = df[['timestamp','SML','SMU']].sort_values('timestamp').set_index('timestamp')

    if verbose:
        print(f"Loaded {len(df):,} rows from {df.index.min()} to {df.index.max()}")
        yrs = sorted(df.index.year.unique().tolist())
        print("Years present (first few):", yrs[:10])
    return df

# =========================
# SOPHIE core (faithful to Forsyth et al., 2015)
# =========================
def assert_strict_one_minute_cadence(index, tol_sec=1.0):
    if not index.is_monotonic_increasing:
        raise ValueError("Time index is not strictly increasing.")
    if index.has_duplicates:
        raise ValueError("Time index has duplicate timestamps.")
    diffs = np.diff(index.view('int64')) / 1e9  # seconds
    if diffs.size == 0:
        raise ValueError("Not enough samples to infer cadence.")
    dt_seconds = float(np.median(diffs))
    if abs(dt_seconds - 60.0) > tol_sec:
        raise ValueError(f"SOPHIE requires 1-minute cadence: inferred {dt_seconds:.3f} s per sample.")
    return dt_seconds

def butter_lowpass_filter(data, cutoff_minutes, dt_seconds, order=4):
    fs = 1.0 / dt_seconds
    f_c = 1.0 / (cutoff_minutes * 60.0)
    try:
        b, a = butter(order, f_c, btype='low', fs=fs)
    except TypeError:
        Wn_norm = f_c / (fs / 2.0)
        if not (0 < Wn_norm < 1):
            raise ValueError(f"Normalized cutoff {Wn_norm:.3f} out of (0, 1).")
        b, a = butter(order, Wn_norm, btype='low')
    return filtfilt(b, a, data)

def three_point_derivative(x, dt_seconds):
    x = np.asarray(x, dtype=float)
    d = np.empty_like(x, dtype=float)
    if len(x) < 3:
        d[:] = 0.0
        if len(x) >= 2:
            d[1:] = (x[1:] - x[:-1]) / dt_seconds
            d[0] = d[1]
        return d
    d[1:-1] = (x[2:] - x[:-2]) / (2.0 * dt_seconds)
    d[0] = (x[1] - x[0]) / dt_seconds
    d[-1] = (x[-1] - x[-2]) / dt_seconds
    return d

def segment_phases(df_in, col='phase'):
    times = df_in.index
    phases = df_in[col].values
    segments = []
    if len(times) == 0:
        return segments
    start = times[0]; current = phases[0]
    for t, p in zip(times[1:], phases[1:]):
        if p != current:
            segments.append((start, t, current))
            start = t; current = p
    segments.append((start, times[-1], current))
    return segments

def count_onsets(phases):
    phases = np.array(phases, dtype=object)
    exp_count = np.sum((phases[1:] != phases[:-1]) & (phases[1:] == 'expansion'))
    rec_count = np.sum((phases[1:] != phases[:-1]) & (phases[1:] == 'recovery'))
    return exp_count, rec_count

# =========================
# Stage 2: triad removal (faithful to paper)
# =========================
def refine_stage2(df_in, base_col='phase', max_loops=200):
    df = df_in.copy()
    if base_col not in df.columns:
        base_col = 'phase'
    phase2 = df[base_col].astype(str).to_numpy()
    idx = df.index

    loop = 0
    while True:
        changed = False
        df_temp = df.copy()
        df_temp['__phase_tmp__'] = phase2
        segs = segment_phases(df_temp, '__phase_tmp__')

        for i in range(1, len(segs) - 1):
            prev_s, prev_e, prev_ph = segs[i - 1]
            s, e, ph = segs[i]
            next_s, next_e, next_ph = segs[i + 1]
            if ph != 'growth':
                continue
            growth_dur = (e - s).total_seconds() / 60.0

            # A) expansion -> growth -> recovery
            if prev_ph == 'expansion' and next_ph == 'recovery':
                neighbor_gap_min = (next_s - prev_e).total_seconds() / 60.0
                if neighbor_gap_min <= 30.0:
                    window = df.loc[prev_e:next_s, 'SML']
                    if len(window) > 0:
                        mid_t = window.idxmin()
                        mask_exp = (idx > prev_e) & (idx <= mid_t)
                        mask_rec = (idx > mid_t) & (idx <= next_s)
                        if mask_exp.any() or mask_rec.any():
                            phase2[mask_exp] = 'expansion'
                            phase2[mask_rec] = 'recovery'
                            changed = True
                            break

            # B) recovery -> growth -> expansion
            elif prev_ph == 'recovery' and next_ph == 'expansion':
                if growth_dur < 30.0:
                    window = df.loc[prev_e:next_s, 'SML']
                    if len(window) > 0:
                        mid_t = window.idxmax()
                        mask_rec = (idx > prev_e) & (idx <= mid_t)
                        mask_exp = (idx > mid_t) & (idx <= next_s)
                        if mask_rec.any() or mask_exp.any():
                            phase2[mask_rec] = 'recovery'
                            phase2[mask_exp] = 'expansion'
                            changed = True
                            break

        loop += 1
        if not changed:
            break
        if loop >= max_loops:
            warnings.warn(f"refine_stage2 hit max_loops={max_loops}; proceeding with current phases.")
            break

    df['phase'] = phase2
    return df

# =========================
# Stage 2: six cleanup rules (order matters)
# =========================
def enforce_short_phase_rules_sophie(df_in, max_loops=300):
    df = df_in.copy()
    loop = 0
    while True:
        changed = False
        segs = segment_phases(df, 'phase')
        new_phase = df['phase'].astype(str).to_numpy()
        idx = df.index

        def apply(s, e, to_phase):
            nonlocal changed, new_phase
            mask = (idx >= s) & (idx <= e)
            if mask.any():
                new_phase[mask] = to_phase
                changed = True

        for i in range(1, len(segs) - 1):
            prev_s, prev_e, prev_ph = segs[i - 1]
            s, e, ph = segs[i]
            next_s, next_e, next_ph = segs[i + 1]
            dur_min = (e - s).total_seconds() / 60.0

            if ph == 'expansion' and dur_min < 10 and prev_ph == 'growth' and next_ph == 'growth':
                apply(s, e, 'growth'); break
            if ph == 'recovery' and dur_min < 10 and prev_ph == 'growth' and next_ph == 'growth':
                apply(s, e, 'growth'); break
            if ph == 'growth' and dur_min < 30 and prev_ph == 'expansion' and next_ph == 'expansion':
                apply(s, e, 'expansion'); break
            if ph == 'growth' and dur_min < 30 and prev_ph == 'recovery' and next_ph == 'recovery':
                apply(s, e, 'recovery'); break
            if ph == 'recovery' and dur_min < 30 and prev_ph == 'growth' and next_ph == 'growth':
                apply(s, e, 'growth'); break
            if ph == 'recovery' and dur_min < 30 and ((prev_ph == 'growth' and next_ph == 'expansion') or
                                                     (prev_ph == 'expansion' and next_ph == 'growth')):
                apply(s, e, 'expansion'); break

        df['phase'] = new_phase
        loop += 1
        if not changed:
            break
        if loop >= max_loops:
            warnings.warn(f"enforce_short_phase_rules hit max_loops={max_loops}; proceeding with current phases.")
            break
    return df

def compute_phases_with_thresholds(df_in, EPT_value, rec_percentile):
    df = df_in.copy()
    pos_vals = df['dSML_dt'][df['dSML_dt'] > 0]
    if len(pos_vals) == 0:
        warnings.warn("No positive dSML/dt values; setting RPT=+inf (no recoveries).")
        RPT_value = np.inf
    else:
        RPT_value = np.percentile(pos_vals, rec_percentile)

    phases = []
    for val in df['dSML_dt']:
        if val < -EPT_value:
            phases.append('expansion')
        elif val > RPT_value:
            phases.append('recovery')
        else:
            phases.append('growth')
    return RPT_value, phases

# =========================
# Onset timing adjustment (unfiltered derivative, within 20 min)
# =========================
def adjust_expansion_onsets_once(df_in, EPT_value, dt_seconds=60.0):
    df = df_in.copy()
    dSML_dt_raw = three_point_derivative(df['SML'].values, dt_seconds)
    phases_list = df['phase'].astype(str).tolist()
    phases_arr = np.array(phases_list, dtype=object)
    N = len(phases_arr)
    nwin_20min = int(round(20 * 60.0 / dt_seconds))

    onset_idxs = np.where((phases_arr == 'expansion') & (np.roll(phases_arr, 1) != 'expansion'))[0]

    for onset_idx in onset_idxs:
        k = onset_idx + 1
        while k < N and phases_arr[k] == 'expansion':
            k += 1
        end_idx = k
        search_end = min(onset_idx + nwin_20min, end_idx - 1)
        if search_end <= onset_idx:
            continue

        for j in range(onset_idx, search_end):
            if (dSML_dt_raw[j] < -EPT_value) and (dSML_dt_raw[j + 1] < -EPT_value):
                prev_phase = phases_list[onset_idx - 1] if onset_idx > 0 else 'growth'
                if j > onset_idx:
                    phases_list[onset_idx:j] = [prev_phase] * (j - onset_idx)
                break

    return phases_list

# =========================
# Stage 3 (dense): optimize RPT, applying Stage 2 + onset adjust per candidate
# =========================
def optimize_rpt_after_full_stage2(df_in, EPT_value, dt_seconds=60.0,
                                   search_range=None, verbose=True):
    if search_range is None:
        search_range = np.arange(60.0, 100.0, 1.0, dtype=float)

    best = (float('inf'), None, None)
    total = len(search_range)

    for i, r in enumerate(search_range, 1):
        RPT_value, phases = compute_phases_with_thresholds(df_in, EPT_value, r)

        df_tmp = df_in.copy()
        df_tmp['phase'] = phases

        df_tmp = refine_stage2(df_tmp, base_col='phase', max_loops=200)
        df_tmp = enforce_short_phase_rules_sophie(df_tmp, max_loops=300)

        df_tmp['phase'] = adjust_expansion_onsets_once(df_tmp, EPT_value, dt_seconds)

        n_exp, n_rec = count_onsets(df_tmp['phase'].values)
        diff = abs(n_exp - n_rec)

        if verbose:
            print(f"    RPT pct={r:.0f} -> diff={diff}, exp={n_exp}, rec={n_rec} [{i}/{total}]")

        if diff < best[0]:
            best = (diff, RPT_value, df_tmp['phase'].tolist())
            if diff == 0:
                break

    return best[1], best[2]

# =========================
# Full SOPHIE pipeline (Stage 1 -> Stage 2 -> Stage 3 with onset-adjust per candidate)
# =========================
def run_sophie_on_df(df_in, EPT_percentile, year=None, rpt_search=None, verbose=True):
    df = df_in.copy()
    dt_seconds = assert_strict_one_minute_cadence(df.index)

    df['SML_filtered'] = butter_lowpass_filter(df['SML'].values, cutoff_minutes=30.0, dt_seconds=dt_seconds)
    df['dSML_dt'] = three_point_derivative(df['SML_filtered'].values, dt_seconds)

    neg_vals = df['dSML_dt'][df['dSML_dt'] < 0]
    if len(neg_vals) == 0:
        warnings.warn("No negative dSML/dt values; setting EPT=+inf (no expansions).")
        EPT_value = np.inf
    else:
        EPT_value = np.percentile(np.abs(neg_vals), EPT_percentile)
    if verbose:
        print(f"  EPT({EPT_percentile}%) = {EPT_value:.5f} nT/s")

    _, phases_stage1 = compute_phases_with_thresholds(df, EPT_value, rec_percentile=90)
    df['phase_stage1'] = phases_stage1

    if rpt_search is None:
        rpt_search = np.arange(60.0, 100.0, 1.0, dtype=float)

    RPT_value, phases_final = optimize_rpt_after_full_stage2(
        df, EPT_value, dt_seconds=dt_seconds, search_range=rpt_search, verbose=verbose
    )
    df['phase'] = phases_final

    df['flag'] = 0
    segments_final = segment_phases(df, 'phase')
    for i, (start, end, ph) in enumerate(segments_final):
        if ph == 'expansion':
            dSML = df.loc[start:end, 'SML'].diff().abs()
            dSMU = df.loc[start:end, 'SMU'].diff().abs()
            dSML = dSML.iloc[1:].replace([np.inf, -np.inf], np.nan).dropna()
            dSMU = dSMU.iloc[1:].replace(0, np.nan).replace([np.inf, -np.inf], np.nan)
            ratio = (dSML / dSMU).replace([np.inf, -np.inf], np.nan).dropna()
            if len(ratio) == 0:
                continue
            if (ratio.mean() < 2) or (ratio.median() < 2):
                df.loc[start:end, 'flag'] = 1
                if i + 1 < len(segments_final) and segments_final[i + 1][2] == 'recovery':
                    rec_start, rec_end, _ = segments_final[i + 1]
                    df.loc[rec_start:rec_end, 'flag'] = 1

    phase_map = {'growth': 1, 'expansion': 2, 'recovery': 3}
    out = []
    segments_final = segment_phases(df, 'phase')
    for start, end, ph in segments_final:
        flag = int(df.loc[start, 'flag'])
        out.append({'start_time': start, 'phase': phase_map[ph], 'flag': flag, 'EPT_percentile': EPT_percentile})
    events_df = pd.DataFrame(out)

    if verbose:
        n_exp, n_rec = count_onsets(df['phase'].values)
        print(f"  RPT(opt) = {RPT_value:.5f} nT/s; onsets: exp={n_exp}, rec={n_rec}")
    return events_df, df, EPT_value, RPT_value

# =========================
# Per-year wrapper
# =========================
def run_sophie_per_year(df_all, EPT_percentile=75, rpt_search=None, years=None, verbose=True):
    if not isinstance(df_all.index, pd.DatetimeIndex):
        raise ValueError("df_all must be indexed by pandas.DatetimeIndex")
    if df_all.index.tz is not None:
        df_all = df_all.tz_convert(None)
    if years is not None:
        df_all = df_all[df_all.index.year.isin(years)]

    events_list, full_list, thr_list = [], [], []
    for yr, df_y in df_all.groupby(df_all.index.year):
        if verbose:
            print(f"\n=== Running SOPHIE for year {yr} ===")
        try:
            events_df, df_full, EPT_value, RPT_value = run_sophie_on_df(
                df_y.copy(), EPT_percentile=EPT_percentile, year=yr, rpt_search=rpt_search, verbose=verbose
            )
        except Exception as e:
            warnings.warn(f"Year {yr} failed: {e}")
            continue
        events_df['year'] = yr
        df_full['year'] = yr
        events_list.append(events_df)
        full_list.append(df_full)
        thr_list.append({'year': yr, 'EPT_value': EPT_value, 'RPT_value': RPT_value})

    if not events_list:
        raise RuntimeError("No yearly results produced—check input data/cadence.")

    events_all = pd.concat(events_list, ignore_index=True).sort_values('start_time').reset_index(drop=True)
    df_full_all = pd.concat(full_list).sort_index()
    thresholds_df = pd.DataFrame(thr_list).sort_values('year').reset_index(drop=True)
    return events_all, df_full_all, thresholds_df

# =========================
# Bz helper: interpolate to AL minute grid
# =========================
def interpolate_bz_to_sml_grid(df_sml, bz_df):
    t_new = df_sml.index.asi8
    t_old = pd.to_datetime(bz_df['EPOCH_TIME']).values.astype('datetime64[ns]').astype('int64')
    bz_vals = pd.to_numeric(bz_df['BZ_GSE'], errors='coerce').to_numpy()
    m = np.isfinite(t_old) & np.isfinite(bz_vals)
    if m.sum() < 2:
        return np.full(len(df_sml), np.nan)
    return np.interp(t_new, t_old[m], bz_vals[m])

# =========================
# 6-panel plot: (a–f) with IMF Bz only in (f), AL labeling
# =========================
def plot_sophie_6panel_window(df_full_year, year, EPT_value, RPT_value, start, end,
                              title_prefix="SOPHIE (AL/AU pipeline)",
                              bz_df=None, bz_label="IMF Bz (GSE)"):
    """
    Panels:
      (a) Unfiltered AL
      (b) 30-min low-pass filtered AL
      (c) dAL/dt (3-pt) with thresholds and vertical crossing markers
      (d) Stage 1 phase ID (preview)
      (e) Final Phase Output (NO Bz overlay)
      (f) IMF Bz (GSE) alone (magenta), aligned to the same time axis
    """
    df = df_full_year.loc[start:end].copy()
    if df.empty:
        print("Selected window is empty.")
        return None

    colors = {'growth': 'green', 'expansion': 'blue', 'recovery': 'red'}
    df['dSML_dt_min'] = df['dSML_dt'] * 60.0  # nT/min (we will label as dAL/dt)
    EPT60, RPT60 = EPT_value * 60.0, RPT_value * 60.0

    # Markers
    phase_change_times = df.index[df['phase'].shift(1) != df['phase']]
    exp_onsets = df.index[(df['phase'].shift(1) != 'expansion') & (df['phase'] == 'expansion')]
    rec_onsets = df.index[(df['phase'].shift(1) != 'recovery') & (df['phase'] == 'recovery')]

    # Threshold crossing markers for panel (c)
    dmin = df['dSML_dt_min']
    cross_low = df.index[((dmin.shift(1) >= -EPT60) & (dmin < -EPT60)) | ((dmin.shift(1) < -EPT60) & (dmin >= -EPT60))]
    cross_high = df.index[((dmin.shift(1) <= RPT60) & (dmin > RPT60)) | ((dmin.shift(1) > RPT60) & (dmin <= RPT60))]

    dstart = df.index.min().strftime("%Y-%m-%d %H:%M")
    dend   = df.index.max().strftime("%Y-%m-%d %H:%M")

    fig, axes = plt.subplots(6, 1, figsize=(16, 18), sharex=True)

    # (a) Unfiltered AL
    axes[0].plot(df.index, df['SML'], color='black', lw=1.0)
    axes[0].set_ylabel('AL (nT)')
    axes[0].set_title(f"(a) {title_prefix} {year} [{dstart} → {dend}]")
    _style_axes(axes[0])

    # (b) Filtered AL (30-min LP)
    axes[1].plot(df.index, df['SML_filtered'], color='black', lw=1.0)
    axes[1].set_ylabel('Filtered AL (nT)')
    axes[1].set_title("(b) 30-min low-pass filtered AL")
    _style_axes(axes[1])

    # (c) dAL/dt with thresholds
    axes[2].plot(df.index, df['dSML_dt_min'], color='black', lw=1.0)
    axes[2].axhline(y=-EPT60, color='blue', linestyle='--', label='Expansion Threshold')
    axes[2].axhline(y=RPT60, color='red', linestyle='--', label='Recovery Threshold')
    for t in cross_low:
        axes[2].axvline(t, color='blue', linestyle=':', linewidth=0.9, alpha=0.6)
    for t in cross_high:
        axes[2].axvline(t, color='red', linestyle=':', linewidth=0.9, alpha=0.6)
    axes[2].set_ylabel('dAL/dt (nT/min)')
    axes[2].set_title("(c) dAL/dt (3-pt) with thresholds and crossing markers")
    axes[2].legend(loc='upper right')
    _style_axes(axes[2])

    # (d) Stage 1 Phase ID (preview)
    if 'phase_stage1' in df.columns:
        for ph, col in colors.items():
            m = (df['phase_stage1'] == ph)
            axes[3].plot(df.index[m], df['SML'][m], linestyle='None', marker='x', color=col, label=ph)
    axes[3].plot(df.index, df['SML'], color='black', lw=0.8, alpha=0.8)
    axes[3].set_ylabel('AL (nT)')
    axes[3].set_title("(d) Stage 1 Phase ID (growth=green, expansion=blue, recovery=red)")
    axes[3].legend(loc='upper right')
    _style_axes(axes[3])

    # (e) Final Phase Output (Stage 2+3), NO Bz overlay
    for ph, col in colors.items():
        m = (df['phase'] == ph)
        axes[4].plot(df.index[m], df['SML'][m], linestyle='None', marker='x', color=col, label='_nolegend_')
    axes[4].plot(df.index, df['SML'], color='black', lw=0.8, alpha=0.8)
    for t in phase_change_times:
        axes[4].axvline(t, color='gray', linestyle=':', linewidth=0.9, alpha=0.7)
    for t in exp_onsets:
        axes[4].axvline(t, color='blue', linestyle=':', linewidth=1.0, alpha=0.8)
    for t in rec_onsets:
        axes[4].axvline(t, color='red', linestyle=':', linewidth=1.0, alpha=0.8)
    axes[4].set_ylabel('AL (nT)')
    axes[4].set_title("(e) Final Phase Output")
    _style_axes(axes[4])

    # (f) IMF Bz only (magenta)
    axes[5].set_title("(f) IMF Bz (GSE)")
    if bz_df is not None and not getattr(bz_df, 'empty', True):
        bz_win = bz_df[(pd.to_datetime(bz_df['EPOCH_TIME']) >= df.index.min()) &
                       (pd.to_datetime(bz_df['EPOCH_TIME']) <= df.index.max())].copy()
        if not bz_win.empty:
            bz_interp = interpolate_bz_to_sml_grid(df, bz_win)
            axes[5].plot(df.index, bz_interp, color='magenta', lw=1.2, label=bz_label)
            axes[5].set_ylabel('IMF Bz (nT)', color='magenta')
            axes[5].tick_params(axis='y', labelcolor='magenta')
            axes[5].grid(True, alpha=0.3)
            finite = np.isfinite(bz_interp)
            if finite.any():
                ymin = float(np.nanmin(bz_interp[finite]))
                ymax = float(np.nanmax(bz_interp[finite]))
                pad = max(0.1 * (ymax - ymin), 0.5) if ymax != ymin else 1.0
                axes[5].set_ylim(ymin - pad, ymax + pad)
    else:
        axes[5].text(0.02, 0.6, "No Bz provided", transform=axes[5].transAxes, color='magenta')
        axes[5].set_ylabel('IMF Bz (nT)', color='magenta')
    _style_axes(axes[5])

    plt.tight_layout()
    return fig

# =========================
# RUN: load file, process chosen year (from start), slice window, plot (a–f)
# =========================
file_path = r""        # AL/AU file
bz_file_path = r""  # Bz file

# 1) Load AL/AU
df_all = load_al_au_to_sml_smu_from_pipe(file_path, verbose=True)

# 2) Choose your window
start = pd.Timestamp("2011-05-28 08:00:00")
end   = pd.Timestamp("2011-05-28 10:59:00")

# 3) Run SOPHIE for the year matching 'start'
year_to_plot = start.year
if end.year != year_to_plot:
    print(f"Note: window crosses years ({year_to_plot} → {end.year}); running SOPHIE for {year_to_plot} only.")
events_y, df_full_y, thresholds_y = run_sophie_per_year(
    df_all, EPT_percentile=75, years=[year_to_plot], rpt_search=None, verbose=True
)

print(f"\nPer-year thresholds for {year_to_plot} (nT/s):")
print(thresholds_y)

sel = thresholds_y.loc[thresholds_y['year'] == year_to_plot]
if sel.empty:
    raise ValueError(f"Year {year_to_plot} not found in thresholds_y.")
EPT_value_y = float(sel['EPT_value'].iloc[0])
RPT_value_y = float(sel['RPT_value'].iloc[0])

# 4) Load Bz (date time BZ_GSE format)
bz_df = None
if bz_file_path is not None:
    tmp = pd.read_csv(
        bz_file_path, sep=r'\s+', header=None,
        names=['date','time','BZ_GSE'], engine='python'
    )
    tmp['EPOCH_TIME'] = pd.to_datetime(
        tmp['date'].astype(str).str.strip() + ' ' + tmp['time'].astype(str).str.strip(),
        format="%d-%m-%Y %H:%M:%S.%f", errors='coerce'
    )
    tmp['BZ_GSE'] = pd.to_numeric(tmp['BZ_GSE'], errors='coerce')
    tmp.loc[tmp['BZ_GSE'].abs() >= 9999, 'BZ_GSE'] = np.nan  # drop fills
    bz_df = tmp.dropna(subset=['EPOCH_TIME','BZ_GSE'])[['EPOCH_TIME','BZ_GSE']].sort_values('EPOCH_TIME')

# 5) Plot the 6-panel window (IMF Bz is panel f)
fig = plot_sophie_6panel_window(
    df_full_y, year=year_to_plot, EPT_value=EPT_value_y, RPT_value=RPT_value_y,
    start=start, end=end, bz_df=bz_df
)
plt.show()