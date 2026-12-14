import os
import re
import glob
import concurrent.futures
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:
    _tqdm = None

CHANNELS_OLD = [
    'Fp1', 'F3', 'C3', 'P3', 'F7', 'T3', 'T5', 'O1', 'Fz', 'Cz', 'Pz',
    'Fp2', 'F4', 'C4', 'P4', 'F8', 'T4', 'T6', 'O2', 'EKG'
]
CHANNELS_CHANGE = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8', 'EKG': 'ECG'}
CHANNELS = [CHANNELS_CHANGE.get(ch, ch) for ch in CHANNELS_OLD]

# Regex: base name ends with _1sWin, optionally followed by _<integer> (position)
_SINGLE_RE = re.compile(r'^(.+_1sWin)_(-?\d+)$')
# Regex: strip position suffix + .npy from a full npy filename (scan_manifest_for_empty)
_POS_SUFFIX_RE = re.compile(r'_-?\d+\.npy$')


def _load_npy(filepath):
    data = np.asarray(np.load(filepath, allow_pickle=False))
    data = np.squeeze(data)
    if len(CHANNELS) not in data.shape:
        raise ValueError(f"Expected {len(CHANNELS)}-channel data, got shape {data.shape}")
    channel_axis = data.shape.index(len(CHANNELS))
    return np.moveaxis(data, channel_axis, 0).reshape(len(CHANNELS), -1).T  # (samples, channels)


def _make_plot_data(data, channels):
    """Scale and vertically offset channels for waterfall display."""
    scale = np.nanpercentile(np.abs(data), 99)
    if not np.isfinite(scale) or scale == 0:
        scale = 1.0
    offsets = np.arange(len(channels) - 1, -1, -1)
    return data / scale + offsets, offsets


def plot_fromNPY(
    npy_file_name,
    npy_filepath=None,
    sampling_rate=128,
    save_fig=False,
    save_path=None,
    dpi=150,
):
    """
    Plot raw EEG data from a .npy file (ECG channel excluded).

    Parameters
    ----------
    npy_file_name : str
        File name with or without .npy extension.
        - Base name (e.g. 'aeeg_annotations_05082025_SpikeNet2_row108_1sWin'):
          all matching position windows are discovered and plotted concatenated,
          with a red line at the annotation center (t=0) and grey dividers between windows.
        - Single-window name (e.g. '..._row108_1sWin_0' or '..._1sWin_-4'):
          only that window is plotted.
    npy_filepath : str, optional
        Directory containing the .npy files. Defaults to current directory.
    sampling_rate : int, optional
        Sampling rate in Hz. Default 128.
    save_fig : bool, optional
        Save the figure to disk. Default False.
    save_path : str, optional
        Full path for saving. If None and save_fig=True, saves in npy_filepath.
    dpi : int, optional
        Resolution when saving. Default 150.
    """
    if npy_filepath is None:
        npy_filepath = '.'

    base = npy_file_name.removesuffix('.npy')

    # Exclude ECG channel from plotting
    plot_channels = [ch for ch in CHANNELS if ch != 'ECG']
    plot_indices = [CHANNELS.index(ch) for ch in plot_channels]

    match = _SINGLE_RE.match(base)
    if match:
        _plot_single(base, npy_filepath, plot_channels, plot_indices, sampling_rate, save_fig, save_path, dpi)
    else:
        _plot_multi(base, npy_filepath, plot_channels, plot_indices, sampling_rate, save_fig, save_path, dpi)


def _plot_single(base, npy_filepath, plot_channels, plot_indices, sampling_rate, save_fig, save_path, dpi):
    data = _load_npy(os.path.join(npy_filepath, base + '.npy'))
    data_plot = data[:, plot_indices]
    time = np.arange(len(data_plot)) / sampling_rate

    plot_data, offsets = _make_plot_data(data_plot, plot_channels)

    fig, ax = plt.subplots(figsize=(14, 8))
    for i, ch in enumerate(plot_channels):
        ax.plot(time, plot_data[:, i], linewidth=0.7, label=ch)

    ax.set_yticks(offsets)
    ax.set_yticklabels(plot_channels)
    ax.set_xlabel("Time (seconds)")
    ax.set_title(base)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    if save_fig:
        out = save_path or os.path.join(npy_filepath, base + '.png')
        plt.savefig(out, dpi=dpi, bbox_inches='tight')
        print(f"Saved → {out}")

    plt.show()


def _plot_multi(base, npy_filepath, plot_channels, plot_indices, sampling_rate, save_fig, save_path, dpi):
    pattern = os.path.join(npy_filepath, base + '_*.npy')
    found = glob.glob(pattern)
    if not found:
        raise FileNotFoundError(f"No files found matching: {pattern}")

    pos_re = re.compile(re.escape(base) + r'_(-?\d+)\.npy$')
    file_positions = [
        (int(m.group(1)), f)
        for f in found
        if (m := pos_re.search(f))
    ]
    if not file_positions:
        raise FileNotFoundError(f"No position-suffixed files found for: {base}")

    file_positions.sort(key=lambda x: x[0])
    positions, files = zip(*file_positions)

    signals, file_lengths = [], []
    for f in files:
        data = _load_npy(f)
        signals.append(data)
        file_lengths.append(len(data))

    concatenated = np.concatenate(signals, axis=0)[:, plot_indices]
    total_samples = len(concatenated)

    # t=0 at annotation center (middle of the window where position==0)
    zero_index = list(positions).index(0) if 0 in positions else len(positions) // 2
    annotation_sample = sum(file_lengths[:zero_index]) + file_lengths[zero_index] / 2
    time_offset = annotation_sample / sampling_rate
    time = np.arange(total_samples) / sampling_rate - time_offset

    plot_data, offsets = _make_plot_data(concatenated, plot_channels)

    fig, ax = plt.subplots(figsize=(18, 10))
    for i, ch in enumerate(plot_channels):
        ax.plot(time, plot_data[:, i], linewidth=0.7, label=ch)

    # Grey dividers between consecutive windows
    cumulative = np.cumsum(file_lengths)
    for boundary in cumulative[:-1]:
        ax.axvline(boundary / sampling_rate - time_offset, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    ax.axvline(0, color="red", linewidth=1.5, label="Annotation")
    ax.set_yticks(offsets)
    ax.set_yticklabels(plot_channels)
    ax.set_xlabel("Time (seconds)")
    ax.set_title(f"{base}  |  {len(files)} windows  ({positions[0]}s to {positions[-1]}s from annotation)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7)
    plt.tight_layout()

    if save_fig:
        out = save_path or os.path.join(npy_filepath, base + '_allWindows.png')
        plt.savefig(out, dpi=dpi, bbox_inches='tight')
        print(f"Saved → {out}")

    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Empty-window detection
# ─────────────────────────────────────────────────────────────────────────────

def _check_file_empty(filepath, nan_thresh, fs=None) -> dict:
    """Load one .npy file and return emptiness stats including a reason string."""
    try:
        if fs is not None:
            with fs.open(filepath, 'rb') as f:
                data = np.asarray(np.load(f, allow_pickle=False)).squeeze()
        else:
            data = np.asarray(np.load(filepath, allow_pickle=False)).squeeze()
        nan_frac = float(np.isnan(data).mean())
        all_zero = bool(np.nanmax(np.abs(data)) == 0) if not np.all(np.isnan(data)) else False
        is_empty = nan_frac >= nan_thresh or all_zero
        reason = 'ok' if not is_empty else ('nan' if nan_frac >= nan_thresh else 'all_zero')
        return {'nan_frac': nan_frac, 'all_zero': all_zero, 'is_empty': is_empty, 'reason': reason}
    except Exception as e:
        return {'nan_frac': float('nan'), 'all_zero': False, 'is_empty': True,
                'reason': 'error', 'error': str(e)}


def _build_file_index(npy_filepath, fs=None) -> dict:
    """Return {base_name: [(pos, full_path), ...]} from a single directory scan.

    fs : gcsfs.GCSFileSystem or None
        If provided, lists files via GCS; otherwise uses os.listdir.
    """
    index = {}
    fname_re = re.compile(r'^(.+)_(-?\d+)\.npy$')
    base_prefix = npy_filepath.rstrip('/') + '/'
    try:
        if fs is not None:
            all_paths = fs.ls(npy_filepath, detail=False)
            fnames = [p.split('/')[-1] for p in all_paths]
        else:
            fnames = os.listdir(npy_filepath)
    except Exception as exc:
        raise OSError(f"Cannot scan {npy_filepath!r}: {exc}") from exc
    for fname in fnames:
        m = fname_re.match(fname)
        if m:
            base_nm, pos = m.group(1), int(m.group(2))
            index.setdefault(base_nm, []).append((pos, base_prefix + fname))
    return index


def check_windows_empty(
    npy_file_name,
    npy_filepath=None,
    nan_thresh=0.9,
    verbose=True,
    annotation_win=None,
    _file_index=None,
    _fs=None,
) -> tuple[bool, dict, list]:
    """
    Check whether each window is empty (NaN), all-zero, or missing on disk.

    Parameters
    ----------
    npy_file_name : str
        - Base name (e.g. '...row108_1sWin'): checks all position windows.
        - Single-window name (e.g. '...1sWin_0'): checks just that file.
    npy_filepath : str, optional
        Directory containing the .npy files. Defaults to current directory.
    nan_thresh : float, optional
        Fraction of NaN values at or above which a window is flagged empty.
        Default 0.9.
    verbose : bool, optional
        Print a per-window summary. Default True.
    annotation_win : tuple[int, int] or list[int, int], optional
        If given, restrict checking to positions in [lo, hi] (inclusive).
        Positions in this range that have no file on disk are reported as
        'missing' and count as empty. Default None checks all found files
        without missing-position detection.
    _file_index : dict, optional
        Pre-built {base_name: [(pos, path), ...]} from _build_file_index().
        Skips glob when provided. Intended for bulk scanning via
        scan_manifest_for_empty(); not part of the public API.
    _fs : gcsfs.GCSFileSystem, optional
        GCS filesystem object. When provided, file reads use fs.open().
        Not part of the public API — pass use_gcs to scan_manifest_for_empty.

    Returns
    -------
    is_empty : bool
        True if any position is NaN, all-zero, missing (within annotation_win),
        or unreadable.
    result : dict
        {position: {'nan_frac', 'all_zero', 'is_empty', 'reason'}}
        reason is one of: 'ok' | 'nan' | 'all_zero' | 'missing' | 'error'
    empty_flags : list[bool]
        is_empty flag for each position in sorted order.
    """
    if npy_filepath is None:
        npy_filepath = '.'

    base = npy_file_name.removesuffix('.npy')
    match = _SINGLE_RE.match(base)

    if match:
        # Single-window: no position range logic
        result = {base: _check_file_empty(os.path.join(npy_filepath, base + '.npy'), nan_thresh, _fs)}
        is_empty = result[base]['is_empty']
        if verbose:
            _print_empty_summary(result)
        return is_empty, result, [is_empty]

    # ── Multi-window path ────────────────────────────────────────────────────

    # Resolve file list from cache or glob
    if _file_index is not None:
        file_positions = sorted(_file_index.get(base, []), key=lambda x: x[0])
    else:
        pos_re = re.compile(re.escape(base) + r'_(-?\d+)\.npy$')
        found = glob.glob(os.path.join(npy_filepath, base + '_*.npy'))
        file_positions = sorted(
            [(int(m.group(1)), f) for f in found if (m := pos_re.search(f))],
            key=lambda x: x[0],
        )

    result: dict = {}

    if annotation_win is not None:
        win_lo, win_hi = int(annotation_win[0]), int(annotation_win[1])
        # Keep only positions inside the window
        file_positions = [(p, fp) for p, fp in file_positions if win_lo <= p <= win_hi]
        # Mark positions with no file as missing
        existing = {p for p, _ in file_positions}
        for pos in range(win_lo, win_hi + 1):
            if pos not in existing:
                result[pos] = {
                    'nan_frac': float('nan'), 'all_zero': False,
                    'is_empty': True, 'reason': 'missing',
                }

    # Check files that do exist
    for pos, fp in file_positions:
        result[pos] = _check_file_empty(fp, nan_thresh, _fs)

    if not result:
        if verbose:
            print(f"No windows found within range {annotation_win} for: {base}")
        return True, {}, []

    is_empty = any(v['is_empty'] for v in result.values())
    sorted_pos = sorted(result.keys())
    empty_flags = [result[p]['is_empty'] for p in sorted_pos]

    if verbose:
        _print_empty_summary(result)

    return is_empty, result, empty_flags


def _print_empty_summary(result):
    for key in sorted(result.keys()):
        v = result[key]
        status = "EMPTY" if v['is_empty'] else "ok"
        nan_str = (f"{v['nan_frac']*100:.1f}% NaN"
                   if np.isfinite(v.get('nan_frac', float('nan'))) else "NaN unknown")
        reason = v.get('reason', '')
        err = f"  [error: {v['error']}]" if 'error' in v else ''
        print(f"  [{status:5s}]  pos={str(key):6s}  {nan_str}  ({reason}){err}")
    n_empty = sum(v['is_empty'] for v in result.values())
    print(f"  → {n_empty}/{len(result)} windows empty or missing")


# ─────────────────────────────────────────────────────────────────────────────
# Bulk manifest scan
# ─────────────────────────────────────────────────────────────────────────────

def scan_manifest_for_empty(
    manifest_df,
    npy_filepath,
    annotation_win=(-4, 4),
    nan_thresh=0.9,
    npy_file_col='npy_file_name',
    row_col='row',
    n_workers=4,
    save_path=None,
    verbose=True,
    use_gcs=None,
) -> pd.DataFrame:
    """
    Scan all annotation events in manifest_df and report which have missing,
    NaN, or all-zero npy windows.

    Uses a single os.listdir scan of npy_filepath (instead of one glob per
    event) and parallel npy loading via ThreadPoolExecutor for speed.

    Parameters
    ----------
    manifest_df : pd.DataFrame
        Training dataframe with one row per npy window. Required columns:
        `npy_file_col` (e.g. '...row77_1sWin_-4.npy') and `row_col` (int).
    npy_filepath : str
        Local directory containing the .npy files.
    annotation_win : tuple or list of two ints, optional
        Inclusive position range to check. Positions in this range that have
        no file on disk are flagged as 'missing'. Default (-4, 4).
    nan_thresh : float, optional
        NaN fraction threshold. Default 0.9.
    npy_file_col : str, optional
        Column holding per-window npy file names. Default 'npy_file_name'.
    row_col : str, optional
        Column holding the annotation event id. Default 'row'.
    n_workers : int, optional
        ThreadPoolExecutor workers for parallel npy loading. Default 4.
        Set to 1 to disable parallelism.
    save_path : str, optional
        If given, save the result DataFrame to this CSV path.
    verbose : bool, optional
        Print a summary after scanning. Default True.
    use_gcs : bool or None, optional
        True  → use gcsfs to list/read files (required for gs:// paths).
        False → use local filesystem.
        None  → auto-detect: True if npy_filepath starts with 'gs://'.

    Returns
    -------
    pd.DataFrame
        One row per annotation event. Columns:
          row, base_name, is_empty,
          n_missing, n_nan, n_allzero, n_error, n_ok,
          missing_positions, nan_positions, allzero_positions
        Rows where is_empty=True should be excluded from training.

    Usage example
    -------------
    scan_df = scan_manifest_for_empty(df, DATA_DIR, annotation_win=ANNOTATION_WIN)
    scan_df.to_csv('Data_lastwish/windows_audit.csv', index=False)

    # Filter: keep only annotation events where all windows are clean
    ok_rows  = set(scan_df.loc[~scan_df['is_empty'], 'row'])
    df_clean = df[df['row'].isin(ok_rows)].reset_index(drop=True)
    """
    # ── GCS filesystem setup ──────────────────────────────────────────────────
    if use_gcs is None:
        use_gcs = npy_filepath.startswith('gs://')
    if use_gcs:
        import gcsfs
        fs = gcsfs.GCSFileSystem()
    else:
        fs = None

    # ── Pre-scan directory once ───────────────────────────────────────────────
    file_index = _build_file_index(npy_filepath, fs=fs)

    # ── Extract unique (row_id, base_name) pairs ─────────────────────────────
    tmp = manifest_df[[row_col, npy_file_col]].copy()
    tmp['_base'] = tmp[npy_file_col].apply(
        lambda fn: _POS_SUFFIX_RE.sub('', fn)
    )
    events = (tmp.groupby(row_col, sort=True)['_base']
                 .first()
                 .reset_index()
                 .rename(columns={'_base': 'base_name'}))
    event_tuples = list(events.itertuples(index=False, name=None))

    # ── Per-event check ───────────────────────────────────────────────────────
    def _check_event(row_id, base_name):
        is_empty, result, _ = check_windows_empty(
            base_name, npy_filepath=npy_filepath,
            nan_thresh=nan_thresh, verbose=False,
            annotation_win=annotation_win,
            _file_index=file_index,
            _fs=fs,
        )

        def _pos_list(reason):
            return sorted(p for p, v in result.items() if v.get('reason') == reason)

        return {
            row_col:             row_id,
            'base_name':         base_name,
            'is_empty':          is_empty,
            'n_missing':         sum(1 for v in result.values() if v.get('reason') == 'missing'),
            'n_nan':             sum(1 for v in result.values() if v.get('reason') == 'nan'),
            'n_allzero':         sum(1 for v in result.values() if v.get('reason') == 'all_zero'),
            'n_error':           sum(1 for v in result.values() if v.get('reason') == 'error'),
            'n_ok':              sum(1 for v in result.values() if v.get('reason') == 'ok'),
            'missing_positions': _pos_list('missing'),
            'nan_positions':     _pos_list('nan'),
            'allzero_positions': _pos_list('all_zero'),
        }

    # ── Run (parallel or sequential) ─────────────────────────────────────────
    rows = []
    n_events = len(event_tuples)
    pbar_kwargs = dict(total=n_events, desc="Scanning windows", unit="event")

    def _wrap_pbar(iterable, pbar):
        for item in iterable:
            yield item
            pbar.update(1)

    if _tqdm is not None:
        pbar_ctx = _tqdm(**pbar_kwargs)
    else:
        import contextlib
        pbar_ctx = contextlib.nullcontext()

    with pbar_ctx as pbar:
        if n_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                futs = {ex.submit(_check_event, rid, base): (rid, base)
                        for rid, base in event_tuples}
                for fut in concurrent.futures.as_completed(futs):
                    rows.append(fut.result())
                    if pbar is not None:
                        pbar.update(1)
        else:
            for rid, base in event_tuples:
                rows.append(_check_event(rid, base))
                if pbar is not None:
                    pbar.update(1)

    out_df = pd.DataFrame(rows).sort_values(row_col).reset_index(drop=True)

    if save_path is not None:
        out_df.to_csv(save_path, index=False)
        if verbose:
            print(f"Saved audit → {save_path}")

    if verbose:
        n_empty = int(out_df['is_empty'].sum())
        n_total = len(out_df)
        print(f"Scanned {n_total:,} annotation events  ({npy_filepath})")
        print(f"  {n_empty:,} / {n_total:,} empty or incomplete")
        if n_empty:
            print(f"    missing-file events : {int((out_df['n_missing'] > 0).sum()):,}")
            print(f"    nan-window events   : {int((out_df['n_nan']     > 0).sum()):,}")
            print(f"    all-zero events     : {int((out_df['n_allzero'] > 0).sum()):,}")

    return out_df


# ─────────────────────────────────────────────────────────────────────────────
# Vertex AI run dashboard
# ─────────────────────────────────────────────────────────────────────────────

def plot_vertexAIresult(
    datetime_str,
    base_gcs_dir='gs://nex_quarantine/m356280/SpikeNet2/model_finetuned',
    figsize=(22, 6),
    save_fig=False,
    save_path=None,
    dpi=150,
):
    """Plot a training-run dashboard from artefacts saved to GCS by train_lastwish.py.

    Downloads metrics.csv (loss curves) and ROC PNG images from the timestamped
    run directory and renders them as a single figure.

    Parameters
    ----------
    datetime_str : str
        Timestamp of the training run, e.g. '20250929_083142'.  This is the
        sub-directory name created by SAVE_DIR in train_lastwish.py.
    base_gcs_dir : str
        Parent GCS path containing the timestamped run directories.
    figsize : tuple
        Figure size in inches (width, height).
    save_fig : bool
        If True, save the figure to disk.
    save_path : str or None
        Output path.  Defaults to '{datetime_str}_result.png' in cwd.
    dpi : int
        Resolution when saving.  Default 150.

    Artefacts loaded
    ----------------
    metrics.csv   — per-epoch train_loss + val_loss from PL's CSVLogger
    ROC_val.png   — ROC curve for the validation split
    ROC_test.png  — ROC curve for the test split
    ROC_train.png — ROC curve for the training split (if present)
    """
    import io
    try:
        import gcsfs as _gcsfs
    except ImportError:
        raise ImportError('gcsfs is required:  pip install gcsfs')

    # Validated categorical palette (adjacent pair, blue=s1, orange=s2)
    _C = {
        'train':   '#2a78d6',   # series 1 — blue
        'val':     '#eb6834',   # series 2 — orange
        'grid':    '#e1e0d9',   # hairline grid
        'muted':   '#898781',   # axis ticks / secondary chrome
        'ink_sec': '#52514e',   # axis labels
        'ink':     '#0b0b0b',   # primary ink
    }

    gcs_dir = base_gcs_dir.rstrip('/') + '/' + datetime_str.strip('/') + '/'
    fs = _gcsfs.GCSFileSystem()

    # ── Load metrics CSV ──────────────────────────────────────────────────────
    metrics = None
    try:
        with fs.open(gcs_dir + 'metrics.csv') as f:
            metrics = pd.read_csv(f)
        print(f'Loaded metrics: {len(metrics):,} rows  |  columns: {list(metrics.columns)}')
    except Exception as exc:
        print(f'[WARN] metrics.csv not available: {exc}')

    # ── Load ROC images ───────────────────────────────────────────────────────
    roc_imgs = {}
    for split in ['val', 'test', 'train']:
        try:
            with fs.open(gcs_dir + f'ROC_{split}.png', 'rb') as f:
                roc_imgs[split] = plt.imread(io.BytesIO(f.read()))
        except Exception:
            pass

    if metrics is None and not roc_imgs:
        raise FileNotFoundError(f'No results found under {gcs_dir}')

    # ── Figure layout ─────────────────────────────────────────────────────────
    from matplotlib.gridspec import GridSpec

    n_roc = len(roc_imgs)
    fig   = plt.figure(figsize=figsize, facecolor='#fcfcfb')
    gs    = GridSpec(1, 1 + n_roc, figure=fig,
                     width_ratios=[1.8] + [1.0] * n_roc,
                     wspace=0.3)
    ax_loss  = fig.add_subplot(gs[0, 0])
    roc_axes = [fig.add_subplot(gs[0, 1 + i]) for i in range(n_roc)]

    ax_loss.set_facecolor('#fcfcfb')

    # ── Panel 1: loss curves ──────────────────────────────────────────────────
    if metrics is not None:
        cols = metrics.columns.tolist()

        # Resolve column names: PL appends _epoch when on_step+on_epoch both True
        train_col = next(
            (c for c in ['train_loss_epoch', 'train_loss'] if c in cols), None
        )
        val_col = 'val_loss' if 'val_loss' in cols else None

        def _epoch_series(col):
            return (metrics[['epoch', col]]
                    .dropna(subset=[col])
                    .groupby('epoch', as_index=False)[col].last()
                    .sort_values('epoch'))

        if train_col:
            tr = _epoch_series(train_col)
            ax_loss.plot(tr['epoch'], tr[train_col],
                         color=_C['train'], linewidth=2, label='Train loss',
                         solid_capstyle='round')

        if val_col:
            vl = _epoch_series(val_col)
            ax_loss.plot(vl['epoch'], vl[val_col],
                         color=_C['val'], linewidth=2, label='Val loss',
                         solid_capstyle='round')

            # Mark best epoch
            best_i   = vl[val_col].idxmin()
            best_ep  = int(vl.loc[best_i, 'epoch'])
            best_val = float(vl.loc[best_i, val_col])
            n_ep     = int(vl['epoch'].max()) + 1

            ax_loss.axvline(best_ep, color=_C['val'], linestyle='--',
                            linewidth=1, alpha=0.55, zorder=1)
            ax_loss.scatter([best_ep], [best_val], color=_C['val'],
                            s=64, zorder=5, linewidths=0)

            # Place annotation away from the right edge
            offset  = max(1, n_ep * 0.06)
            on_left = best_ep < n_ep * 0.72
            x_text  = best_ep + offset if on_left else best_ep - offset
            ax_loss.annotate(
                f'best val {best_val:.4f}\n(ep {best_ep})',
                xy=(best_ep, best_val),
                xytext=(x_text, best_val),
                fontsize=8.5, color=_C['val'],
                ha='left' if on_left else 'right', va='center',
                arrowprops=dict(arrowstyle='->', color=_C['val'],
                                lw=0.9, shrinkA=5, shrinkB=5),
            )
            ax_loss.set_title(
                f'{n_ep} epoch{"s" if n_ep != 1 else ""}  ·  best val loss at ep {best_ep}',
                fontsize=10, color=_C['ink'],
            )
        else:
            ax_loss.set_title('Training curves', fontsize=10, color=_C['ink'])

        ax_loss.set_xlabel('Epoch', fontsize=9, color=_C['ink_sec'])
        ax_loss.set_ylabel('Loss',  fontsize=9, color=_C['ink_sec'])
        ax_loss.tick_params(colors=_C['muted'], labelsize=8)
        ax_loss.grid(axis='both', color=_C['grid'], linewidth=0.6)
        ax_loss.set_axisbelow(True)
        for sp in ax_loss.spines.values():
            sp.set_color(_C['grid'])
        ax_loss.legend(fontsize=9, framealpha=0.85, edgecolor=_C['grid'],
                       labelcolor=_C['ink_sec'])

    else:
        ax_loss.text(0.5, 0.5, 'metrics.csv not found',
                     ha='center', va='center', transform=ax_loss.transAxes,
                     fontsize=11, color=_C['muted'])
        ax_loss.set_title('Training curves', fontsize=10, color=_C['ink'])

    # ── ROC image panels ──────────────────────────────────────────────────────
    for ax, (split, img) in zip(roc_axes, roc_imgs.items()):
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(f'ROC — {split.capitalize()}', fontsize=10, color=_C['ink'])

    fig.suptitle(
        f'Vertex AI run  ·  {datetime_str}',
        fontsize=13, fontweight='bold', color=_C['ink'], y=1.02,
    )
    plt.tight_layout()

    if save_fig:
        out = save_path or f'{datetime_str}_result.png'
        fig.savefig(out, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f'Saved → {out}')

    plt.show()
