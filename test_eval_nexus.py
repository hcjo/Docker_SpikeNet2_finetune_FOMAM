#!/usr/bin/env python3
"""
test_eval_nexus.py

Test-set evaluation for FOMAML meta-initialized models.

For each meta_init_{strategy}.ckpt found in --fomaml-save-dir, applies the
same inner-loop adaptation used during meta-training to each test subject's
Day-1 recordings (support set), then evaluates on Day-2+ recordings (query).

Outputs: test_results.csv + plots → --save-dir on GCS.

Usage:
    python test_eval_nexus.py \\
      --fomaml-save-dir  gs://.../fomaml_results/20261102_xxxxxx \\
      --save-dir         gs://.../fomaml_results/20261102_xxxxxx \\
      --data-dir-aeeg    gs://.../aeeg/Data/ \\
      --csv-aeeg-full    gs://.../*_lblSummary.csv \\
      --split-csv-aeeg   gs://.../*_tiered_split.csv \\
      --lbl-spike        spike,spike_n_wave,sharp_wave,periodic_discharge \\
      --lbl-baseline     background,artifact,benign_variant
"""

import faulthandler
faulthandler.enable()

import matplotlib
matplotlib.use('Agg')

import argparse
import concurrent.futures
import copy
import gc
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from google.cloud import storage
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from sleeplib.Resnet_15.model import SpikeNet2Temporal
from sleeplib.datasets import TemporalWindowDataset
from sleeplib.montages import CDAC_combine_montage


# ── GCS helpers ────────────────────────────────────────────────────────────────

def _parse_gcs(uri):
    parts = uri.replace('gs://', '').split('/', 1)
    return parts[0], parts[1]


def download_from_gcs(uri, local_path):
    b, n = _parse_gcs(uri)
    storage.Client().bucket(b).blob(n).download_to_filename(local_path)
    print(f'Downloaded {uri} → {local_path}')


def upload_to_gcs(local_path, uri):
    b, n = _parse_gcs(uri)
    storage.Client().bucket(b).blob(n).upload_from_filename(local_path)
    print(f'Uploaded {local_path} → {uri}')


def list_gcs(uri_prefix):
    b, prefix = _parse_gcs(uri_prefix.rstrip('/') + '/')
    return [f'gs://{b}/{bl.name}'
            for bl in storage.Client().list_blobs(b, prefix=prefix)]


def cache_npy_files_from_archive(gcs_archive, local_dir):
    import tarfile
    os.makedirs(local_dir, exist_ok=True)
    flag = local_dir.rstrip('/') + '/.extracted'
    if os.path.exists(flag):
        print(f'[cache] Already extracted at {local_dir}')
        return local_dir.rstrip('/') + '/'
    local_tar = '/tmp/_test_eval_archive.tar.gz'
    download_from_gcs(gcs_archive, local_tar)
    with tarfile.open(local_tar, 'r:gz') as tar:
        tar.extractall(path=local_dir)
    os.remove(local_tar)
    open(flag, 'w').close()
    return local_dir.rstrip('/') + '/'


def cache_npy_files(gcs_dir, local_dir, n_workers=64):
    os.makedirs(local_dir, exist_ok=True)
    flag = local_dir.rstrip('/') + '/.downloaded'
    if os.path.exists(flag):
        print(f'[cache] Already cached at {local_dir}')
        return local_dir.rstrip('/') + '/'
    b, prefix = _parse_gcs(gcs_dir)
    blobs = [bl for bl in storage.Client().list_blobs(b, prefix=prefix.rstrip('/') + '/')
             if bl.name.endswith('.npy')]
    print(f'[cache] Downloading {len(blobs):,} npy files...')
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(lambda bl: bl.download_to_filename(
            os.path.join(local_dir, os.path.basename(bl.name))), blobs))
    print(f'[cache] Done in {time.time()-t0:.0f}s')
    open(flag, 'w').close()
    return local_dir.rstrip('/') + '/'


def cache_npy_files_targeted(gcs_dir, local_dir, filenames, n_workers=64):
    """Download only the named npy files from gcs_dir, skipping already-cached ones."""
    os.makedirs(local_dir, exist_ok=True)
    b, prefix = _parse_gcs(gcs_dir.rstrip('/') + '/')
    to_dl = [(fn, os.path.join(local_dir, fn)) for fn in filenames
              if not os.path.exists(os.path.join(local_dir, fn))]
    if not to_dl:
        print(f'[cache] All {len(filenames):,} files already cached at {local_dir}')
        return local_dir.rstrip('/') + '/'
    print(f'[cache] Downloading {len(to_dl):,} / {len(filenames):,} npy files from {gcs_dir}...')
    t0 = time.time()
    bucket = storage.Client().bucket(b)
    def _dl(item):
        fn, local_path = item
        bucket.blob(prefix + fn).download_to_filename(local_path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(_dl, to_dl))
    print(f'[cache] Done in {time.time()-t0:.0f}s')
    return local_dir.rstrip('/') + '/'


# ── Inner-loop adaptation ──────────────────────────────────────────────────────

_INNER_STAGES_MAP = {
    'last1':      1,
    'last2':      2,
    'all':       -1,
    'anil':       0,
    'anil_last1': 1,
    'head':       0,
}


def _get_inner_params(model, inner_stages):
    head = list(model.temporal_head.parameters())
    if inner_stages == 0:
        return head
    if inner_stages < 0:
        return [p for p in model.parameters() if p.requires_grad]
    total = len(model.backbone.stage_list)
    start = max(0, total - inner_stages)
    bb = []
    for i in range(start, total):
        bb.extend(model.backbone.stage_list[i].parameters())
    return bb + head


def adapt_and_eval(meta_model, inner_stages, support_df, query_df,
                   data_dir, montage, inner_lr, n_inner_steps,
                   inner_batch_size, num_workers, device,
                   full_query_df=None, data_dir_std=None):
    """Adapt meta_model on support_df and evaluate on query_df.

    Returns (metrics, preds, labels, query_row_ids, full_preds, full_labels, full_row_ids)
    where full_* are from inference on full_query_df (if provided, else None).

    data_dir_std: npy directory for support/query datasets when they come from a different
    manifest than full_query_df (e.g. standard manifest vs full-recording manifest).
    Falls back to data_dir when None.
    """
    pin = device.type == 'cuda'
    _sq_dir = data_dir_std if data_dir_std is not None else data_dir

    support_ds = TemporalWindowDataset(support_df, _sq_dir, montage=montage)
    query_ds   = TemporalWindowDataset(query_df,   _sq_dir, montage=montage)
    if len(support_ds) == 0 or len(query_ds) == 0:
        return None

    eff_bs   = min(inner_batch_size, len(support_ds))
    support_dl = DataLoader(support_ds, batch_size=eff_bs, shuffle=True,
                            num_workers=num_workers, pin_memory=pin, drop_last=False)
    query_dl   = DataLoader(query_ds, batch_size=inner_batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)

    fast = copy.deepcopy(meta_model)

    # Enable requires_grad for backbone stages needed in inner loop
    if inner_stages > 0:
        total = len(fast.backbone.stage_list)
        for i in range(max(0, total - inner_stages), total):
            for p in fast.backbone.stage_list[i].parameters():
                p.requires_grad = True
    elif inner_stages < 0:
        for p in fast.backbone.parameters():
            p.requires_grad = True

    fast.train()
    inner_params = _get_inner_params(fast, inner_stages)
    inner_opt    = torch.optim.SGD(inner_params, lr=inner_lr)
    loss_fn      = nn.BCEWithLogitsLoss()

    for _ in range(n_inner_steps):
        for x, y in support_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(fast(x), y.view(-1, 1).float())
            inner_opt.zero_grad()
            loss.backward()
            inner_opt.step()

    fast.eval()
    all_preds, all_labels = [], []
    total_loss, n_batches = 0.0, 0

    with torch.no_grad():
        for x, y in query_dl:
            x, y = x.to(device), y.to(device)
            out = fast(x)
            total_loss += loss_fn(out, y.view(-1, 1).float()).item()
            n_batches  += 1
            all_preds.append(torch.sigmoid(out).cpu().numpy().ravel())
            all_labels.append(y.cpu().numpy().ravel())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    # row IDs in first-occurrence order, matching TemporalWindowDataset groupby order
    query_row_ids = [row for row, _ in query_df.groupby('row', sort=False)]

    try:
        auc = float(roc_auc_score(labels, preds)) if len(np.unique(labels)) >= 2 else float('nan')
    except Exception:
        auc = float('nan')
    pos, neg = labels == 1, labels == 0
    score_gap = float(preds[pos].mean() - preds[neg].mean()) if pos.any() and neg.any() else float('nan')

    # Full-recording inference: run adapted model on ALL annotation events (not just spike/baseline)
    full_preds = full_labels = full_row_ids = None
    if full_query_df is not None and len(full_query_df) > 0:
        try:
            full_ds = TemporalWindowDataset(full_query_df, data_dir, montage=montage)
            if len(full_ds) > 0:
                full_dl = DataLoader(full_ds, batch_size=inner_batch_size, shuffle=False,
                                     num_workers=num_workers, pin_memory=pin, drop_last=False)
                fp_all, fl_all = [], []
                with torch.no_grad():
                    for x, y in full_dl:
                        x, y = x.to(device), y.to(device)
                        out = fast(x)
                        fp_all.append(torch.sigmoid(out).cpu().numpy().ravel())
                        fl_all.append(y.cpu().numpy().ravel())
                full_preds   = np.concatenate(fp_all)
                full_labels  = np.concatenate(fl_all)
                full_row_ids = [row for row, _ in full_query_df.groupby('row', sort=False)]
        except Exception as e:
            print(f'    [WARN] Full-recording inference failed: {e}')

    del fast
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    metrics = {
        'query_loss':    total_loss / max(1, n_batches),
        'val_auc':       auc,
        'val_score_gap': score_gap,
    }
    return metrics, preds, labels, query_row_ids, full_preds, full_labels, full_row_ids


# ── Full-recording metrics helpers ─────────────────────────────────────────────

def _full_recording_metrics(full_preds, full_labels, sens_targets=(0.80, 0.90)):
    """AUC + FAR at target sensitivities from full-recording predictions.

    full_labels: 1=spike, 0=background/N/A (all non-spike treated as negative).
    FAR = FPR = FP / (FP+TN) over all non-spike windows.
    False alarms per hour ≈ FAR × 3600 when each window is 1 s.
    """
    result = {
        'full_auc':         float('nan'),
        'far_at_80':        float('nan'),
        'far_at_90':        float('nan'),
        'n_full_query':     0,
        'n_full_query_pos': 0,
        'n_full_query_neg': 0,
    }
    if full_preds is None or len(full_labels) == 0:
        return result
    result['n_full_query']     = len(full_labels)
    result['n_full_query_pos'] = int(full_labels.sum())
    result['n_full_query_neg'] = int((full_labels == 0).sum())
    if result['n_full_query_pos'] < 1 or result['n_full_query_neg'] < 1:
        return result
    try:
        result['full_auc'] = float(roc_auc_score(full_labels, full_preds))
        fpr_arr, tpr_arr, _ = roc_curve(full_labels, full_preds, pos_label=1)
        for sens, key in zip(sens_targets, ('far_at_80', 'far_at_90')):
            idx = np.where(tpr_arr >= sens)[0]
            if len(idx):
                result[key] = float(fpr_arr[idx[0]])
    except Exception:
        pass
    return result


# ── Plots ──────────────────────────────────────────────────────────────────────

def _make_far_plots(full_seg_df, out_dir, save_gcs):
    """Sensitivity vs FAR curve + per-patient FAR@90% distribution."""
    strategies = [s for s in ['anil', 'anil_last1', 'last2', 'last1', 'all', 'head']
                  if s in full_seg_df['strategy'].unique()]
    colors = {'anil': '#2ecc71', 'anil_last1': '#27ae60', 'last2': '#e74c3c',
              'last1': '#8e44ad', 'all': '#e67e22', 'head': '#95a5a6'}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: aggregated sensitivity-FAR curve per strategy
    ax = axes[0]
    for strat in strategies:
        sub = full_seg_df[full_seg_df['strategy'] == strat]
        y = sub['label'].values.astype(int)
        s = sub['pred_score'].values.astype(float)
        if len(np.unique(y)) < 2:
            continue
        try:
            fpr_arr, tpr_arr, _ = roc_curve(y, s, pos_label=1)
            agg_auc = float(roc_auc_score(y, s))
            ax.plot(fpr_arr, tpr_arr, color=colors.get(strat, 'grey'), linewidth=2,
                    label=f'{strat}  (AUC={agg_auc:.3f})')
        except Exception:
            pass
    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.4)
    ax.axvline(0.10, color='red', linewidth=0.9, linestyle=':', alpha=0.5)
    ax.set_xlabel('False Alarm Rate (FPR)')
    ax.set_ylabel('Sensitivity (TPR)')
    ax.set_title('Full-recording: Sensitivity vs FAR\n(all test subjects pooled per strategy)',
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Plot 2: per-patient FAR@90% box+jitter
    ax = axes[1]
    per_pt_rows = []
    for (subj, strat), grp in full_seg_df.groupby(['subject', 'strategy']):
        y = grp['label'].values.astype(int)
        s = grp['pred_score'].values.astype(float)
        if len(np.unique(y)) < 2:
            continue
        try:
            fpr_arr, tpr_arr, _ = roc_curve(y, s, pos_label=1)
            idx = np.where(tpr_arr >= 0.90)[0]
            far90 = float(fpr_arr[idx[0]]) if len(idx) else float('nan')
            per_pt_rows.append({'subject': subj, 'strategy': strat, 'far_at_90': far90})
        except Exception:
            pass
    if per_pt_rows:
        per_pt_df = pd.DataFrame(per_pt_rows)
        data = [per_pt_df.loc[per_pt_df['strategy'] == s, 'far_at_90'].dropna().values
                for s in strategies]
        bp = ax.boxplot(data, labels=strategies, patch_artist=True, showfliers=False, widths=0.5)
        for patch, strat in zip(bp['boxes'], strategies):
            patch.set_facecolor(colors.get(strat, 'grey'))
            patch.set_alpha(0.6)
        for xi, (strat, vals) in enumerate(zip(strategies, data), start=1):
            ax.scatter(np.full(len(vals), xi) + np.random.uniform(-0.18, 0.18, len(vals)),
                       vals, s=12, alpha=0.5, color=colors.get(strat, 'grey'), zorder=3)
            if len(vals):
                mu = np.nanmean(vals)
                ax.scatter([xi], [mu], marker='D', s=60, color='black', zorder=5)
                ax.text(xi, mu + 0.01, f'{mu:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_title('Per-patient FAR @ 90% sensitivity\n(N/A unlabeled segments counted as negatives)',
                 fontsize=11)
    ax.set_xlabel('Strategy')
    ax.set_ylabel('FAR (FPR)')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Full-recording false alarm analysis  '
                 '(N/A = unlabeled recording time, treated as negative)', fontsize=12)
    fig.tight_layout()
    p = f'{out_dir}/test_far_curves.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    upload_to_gcs(p, save_gcs.rstrip('/') + '/test_far_curves.png')
    print('FAR curve plot saved.')


def _make_test_plots(test_df, out_dir, save_gcs):
    os.makedirs(out_dir, exist_ok=True)
    strategies = [s for s in ['anil', 'anil_last1', 'last2', 'last1', 'all', 'head']
                  if s in test_df['strategy'].unique()]
    colors = {'anil': '#2ecc71', 'anil_last1': '#27ae60', 'last2': '#e74c3c',
              'last1': '#8e44ad', 'all': '#e67e22', 'head': '#95a5a6'}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (metric, ylabel, hline) in zip(axes, [
        ('val_auc',       'Test AUC',                      None),
        ('val_score_gap', 'Test score gap (μ_pos−μ_neg)', 0.0),
        ('query_loss',    'Test query loss',                None),
    ]):
        data = [test_df.loc[test_df['strategy'] == s, metric].dropna().values for s in strategies]
        bp   = ax.boxplot(data, labels=strategies, patch_artist=True, showfliers=False, widths=0.5)
        for patch, strat in zip(bp['boxes'], strategies):
            patch.set_facecolor(colors.get(strat, 'grey'))
            patch.set_alpha(0.6)
        for xi, (strat, vals) in enumerate(zip(strategies, data), start=1):
            ax.scatter(np.full(len(vals), xi) + np.random.uniform(-0.18, 0.18, len(vals)),
                       vals, s=12, alpha=0.5, color=colors.get(strat, 'grey'), zorder=3)
            if len(vals):
                ax.scatter([xi], [np.nanmean(vals)], marker='D', s=60, color='black', zorder=5)
        if hline is not None:
            ax.axhline(hline, color='red', linestyle='--', linewidth=1.0, alpha=0.6)
        ax.set_title(ylabel, fontsize=11, fontweight='bold')
        ax.set_xlabel('Strategy')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, axis='y')
    fig.suptitle('Test-set evaluation: Day-1 inner adaptation → Day-2+ metrics', fontsize=13)
    fig.tight_layout()
    p = f'{out_dir}/test_distributions.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    upload_to_gcs(p, save_gcs.rstrip('/') + '/test_distributions.png')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, ['val_auc', 'val_score_gap']):
        for strat in strategies:
            color = colors.get(strat, 'grey')
            sub   = test_df[test_df['strategy'] == strat].dropna(subset=[metric])
            ax.scatter(sub['n_support_pos'], sub[metric], s=14, alpha=0.5,
                       color=color, label=strat)
        if metric == 'val_score_gap':
            ax.axhline(0, color='red', linestyle='--', linewidth=0.9, alpha=0.5)
        ax.set_xlabel('# positive events (Day-1 support)')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'Support size vs {metric}', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    fig.suptitle('Day-1 support size vs test performance', fontsize=13)
    fig.tight_layout()
    p = f'{out_dir}/test_support_vs_perf.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    upload_to_gcs(p, save_gcs.rstrip('/') + '/test_support_vs_perf.png')

    print(f'Test plots saved to {save_gcs}')


# ── Argument parser ────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='FOMAML test-set evaluation')
    p.add_argument('--fomaml-save-dir',  required=True,
                   help='GCS directory containing meta_init_*.ckpt files')
    p.add_argument('--save-dir',         required=True,
                   help='GCS directory for test_results.csv and plots (can be same as fomaml-save-dir)')
    p.add_argument('--data-dir-aeeg',    required=True)
    p.add_argument('--csv-aeeg-full', required=True,
                   help='Annotation CSV with all labels (spike, baseline, and N/A unlabeled '
                        'segments). Used for both inner-loop support (spike/baseline only) '
                        'and full-recording FAR computation (all labels, N/A treated as '
                        'negative). Same file serves both roles when it already includes N/A.')
    p.add_argument('--csv-aeeg-std', default=None,
                   help='Standard annotation manifest whose row values match the split CSV '
                        'row_number column. Required when --csv-aeeg-full is a full-recording '
                        'manifest with a different row numbering scheme. Used to build a '
                        'source_tse_id → (subject, day_number, split) bridge so that all '
                        'full-recording sessions are correctly assigned to Day-1/Day-2+.')
    p.add_argument('--split-csv-aeeg',   required=True)
    p.add_argument('--data-archive-aeeg', default=None)
    p.add_argument('--data-dir-aeeg-std', default=None,
                   help='GCS directory containing standard (non-full-recording) npy files. '
                        'Required when --csv-aeeg-std is provided, since support/query sets '
                        'come from the standard manifest and their npy files differ from '
                        'those in --data-dir-aeeg (full-recording). Only files for test '
                        'subjects are downloaded.')
    p.add_argument('--data-archive-aeeg-std', default=None,
                   help='GCS tar.gz archive of standard npy files (faster alternative to '
                        '--data-dir-aeeg-std for bulk download).')
    p.add_argument('--lbl-spike',    required=True, type=lambda s: s.split(','))
    p.add_argument('--lbl-baseline', required=True, type=lambda s: s.split(','))
    p.add_argument('--target-tier',  type=int, default=None, choices=[1, 2, 3])
    p.add_argument('--inner-lr',          type=float, default=1e-2)
    p.add_argument('--n-inner-steps',     type=int,   default=5)
    p.add_argument('--inner-batch-size',  type=int,   default=16)
    p.add_argument('--num-workers',       type=int,   default=4)
    p.add_argument('--cache-workers',     type=int,   default=64)
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Load AEEG window CSV once — build both a label-filtered view (support/query metrics)
    # and an unfiltered view (full-recording FAR, includes N/A unlabeled segments).
    # Pandas reads literal "N/A" strings as NaN by default; fillna restores them so
    # isin() checks work correctly and N/A windows survive into the unfiltered view.
    print('Loading window CSV...')
    local_csv = f'/tmp/{os.path.basename(args.csv_aeeg_full)}'
    download_from_gcs(args.csv_aeeg_full, local_csv)
    raw_df = pd.read_csv(local_csv, low_memory=False)
    raw_df['label'] = raw_df['label'].fillna('N/A')
    raw_df['spike'] = raw_df['label'].isin(args.lbl_spike).astype(int)
    # Filtered: only spike + labeled-baseline (excludes N/A) for support & discrimination metrics
    df = raw_df[raw_df['label'].isin(args.lbl_spike) |
                raw_df['label'].isin(args.lbl_baseline)].reset_index(drop=True)

    empty_uri = args.csv_aeeg_full.replace('.csv', '_emptyFileInfo.csv')
    try:
        local_empty = f'/tmp/{os.path.basename(empty_uri)}'
        download_from_gcs(empty_uri, local_empty)
        audit = pd.read_csv(local_empty)
        ok_rows = set(audit.loc[~audit['is_empty'].astype(bool), 'row'])
        n_before = len(raw_df)
        raw_df = raw_df[raw_df['row'].isin(ok_rows)].reset_index(drop=True)
        df     = df[df['row'].isin(ok_rows)].reset_index(drop=True)
        print(f'Empty-file filter: removed {n_before - len(raw_df):,} rows '
              f'(from both filtered and full-recording views)')
    except Exception as exc:
        print(f'[WARN] Empty-file filter skipped: {exc}')

    # Load split CSV
    print('Loading split CSV...')
    local_split = '/tmp/test_eval_split.csv'
    download_from_gcs(args.split_csv_aeeg, local_split)
    split_df = pd.read_csv(local_split)

    if args.target_tier is not None and 'tier' in split_df.columns:
        split_df = split_df[split_df['tier'] == args.target_tier]

    split_cols = split_df[['row_number', 'subject', 'split', 'total_days', 'day_number']].copy()

    # Build a source_tse_id-based split bridge when --csv-aeeg-std is provided.
    # Needed when --csv-aeeg-full is a full-recording manifest whose row values differ
    # from the split CSV's row_number column (which references the standard manifest rows).
    # The bridge maps source_tse_id → (subject, day_number, split, total_days) so that
    # all sessions in the full-recording manifest are correctly assigned to Day-1/Day-2+.
    tse_split_df = None
    if args.csv_aeeg_std:
        print('Building source_tse_id split bridge from standard manifest...')
        local_std = f'/tmp/{os.path.basename(args.csv_aeeg_std)}'
        download_from_gcs(args.csv_aeeg_std, local_std)
        # Read the full standard manifest — reused below to rebuild df with Day-1 data.
        std_full_df = pd.read_csv(local_std, low_memory=False)
        std_tse = std_full_df[['row', 'source_tse_id']].drop_duplicates('row')
        tse_split_df = (std_tse
                        .merge(split_df, left_on='row', right_on='row_number', how='inner')
                        [['source_tse_id', 'subject', 'day_number', 'split', 'total_days']]
                        .drop_duplicates('source_tse_id'))
        print(f'  Bridge: {len(tse_split_df):,} unique recording sessions mapped')

        # The full-recording manifest (--csv-aeeg-full) only contains Day-2+ sessions;
        # the Day-1 (support set) labeled events exist only in the standard manifest.
        # Reconstruct df from the standard manifest so FOMAML adaptation has Day-1 data.
        std_full_df['label'] = std_full_df['label'].fillna('N/A')
        std_full_df['spike'] = std_full_df['label'].isin(args.lbl_spike).astype(int)
        df = (std_full_df[std_full_df['label'].isin(args.lbl_spike) |
                          std_full_df['label'].isin(args.lbl_baseline)]
              .reset_index(drop=True))
        # Apply empty-file filter using the standard manifest's own audit file
        std_audit_uri = args.csv_aeeg_std.replace('.csv', '_emptyFileInfo.csv')
        try:
            local_std_audit = f'/tmp/{os.path.basename(std_audit_uri)}'
            download_from_gcs(std_audit_uri, local_std_audit)
            std_audit = pd.read_csv(local_std_audit)
            ok_rows_std = set(std_audit.loc[~std_audit['is_empty'].astype(bool), 'row'])
            df = df[df['row'].isin(ok_rows_std)].reset_index(drop=True)
            print(f'  Standard manifest empty-file filter: df → {len(df):,} labeled rows')
        except Exception as exc:
            print(f'  [WARN] Standard manifest empty-file filter skipped: {exc}')
            print(f'  df from standard manifest: {len(df):,} labeled rows')
        del std_full_df

    if tse_split_df is not None and 'source_tse_id' in df.columns:
        for _c in ['subject', 'day_number', 'split', 'total_days']:
            if _c in df.columns:
                df = df.drop(columns=[_c])
        df = df.merge(tse_split_df, on='source_tse_id', how='inner')
        print(f'  df (filtered): {len(df):,} rows after source_tse_id join')
    else:
        if 'subject' in df.columns:
            df = df.drop(columns=['subject'])
        df = df.merge(split_cols, left_on='row', right_on='row_number', how='inner').drop(columns=['row_number'])
        print(f'  df (filtered): {len(df):,} rows after row_number join'
              + ('' if args.csv_aeeg_std else
                 ' — pass --csv-aeeg-std if full-recording rows are missing'))

    # Build row→npy_file_name lookup (central window, position=0) for per-segment output
    npy_lookup = {}
    if 'position_from_annotation' in df.columns and 'npy_file_name' in df.columns:
        npy_lookup = (df[df['position_from_annotation'] == 0]
                      .drop_duplicates('row')
                      .set_index('row')['npy_file_name']
                      .to_dict())

    # Build full-recording query set from the already-loaded raw_df (no re-download).
    # Keeps ALL labels including N/A (spike=0 for N/A — correct for FAR denominator).
    print('Building full-recording query set for FAR computation...')
    full_df_raw = raw_df.copy()
    if tse_split_df is not None and 'source_tse_id' in full_df_raw.columns:
        for _c in ['subject', 'day_number', 'split', 'total_days']:
            if _c in full_df_raw.columns:
                full_df_raw = full_df_raw.drop(columns=[_c])
        full_df_raw = full_df_raw.merge(tse_split_df, on='source_tse_id', how='inner')
        print(f'  full_df_raw: {len(full_df_raw):,} rows after source_tse_id join')
    else:
        if 'subject' in full_df_raw.columns:
            full_df_raw = full_df_raw.drop(columns=['subject'])
        full_df_raw = full_df_raw.merge(split_cols, left_on='row', right_on='row_number',
                                        how='inner').drop(columns=['row_number'])
        print(f'  full_df_raw: {len(full_df_raw):,} rows after row_number join'
              + ('' if args.csv_aeeg_std else
                 ' — pass --csv-aeeg-std if full-recording rows are missing'))
    full_query_all = (full_df_raw[(full_df_raw['split'] == 'test') &
                                  (full_df_raw['day_number'] > 1)]
                      .reset_index(drop=True))
    n_na = (full_query_all['label'] == 'N/A').sum()
    print(f'Full-recording query windows: {full_query_all["row"].nunique():,} '
          f'({n_na:,} unlabeled N/A, treated as negative)')

    # Build full-recording row→npy_file_name lookup (central window, position=0).
    # When --csv-aeeg-std is provided, df is rebuilt from the standard manifest and
    # npy_lookup (above) is keyed by standard manifest row IDs. full_df_raw uses the
    # full-recording manifest's row IDs, which are a completely different namespace.
    # Using npy_lookup for full_row_ids would return '' for almost all entries (and
    # wrong values for the few that coincidentally share a row ID), producing NaN in
    # the saved CSVs after the pandas round-trip. Build a separate lookup from full_df_raw.
    full_npy_lookup = {}
    if 'position_from_annotation' in full_df_raw.columns and 'npy_file_name' in full_df_raw.columns:
        full_npy_lookup = (full_df_raw[full_df_raw['position_from_annotation'] == 0]
                           .drop_duplicates('row')
                           .set_index('row')['npy_file_name']
                           .to_dict())
    print(f'  full_npy_lookup: {len(full_npy_lookup):,} entries')

    # Test subjects only
    test_df_all = df[df['split'] == 'test'].copy()
    test_support = test_df_all[test_df_all['day_number'] == 1].reset_index(drop=True)
    test_query   = test_df_all[test_df_all['day_number'] >  1].reset_index(drop=True)

    test_subjects = sorted(
        set(test_support['subject'].unique()) & set(test_query['subject'].unique())
    )
    print(f'Test subjects with Day-1 + Day-2+: {len(test_subjects)}')

    if not test_subjects:
        print('No test subjects found. Check split CSV and --target-tier.')
        return

    # Cache npy files for full-recording inference (full_query_df / FAR computation)
    if args.data_archive_aeeg:
        data_dir = cache_npy_files_from_archive(args.data_archive_aeeg, '/tmp/Data_nexus_aeeg')
    else:
        data_dir = cache_npy_files(args.data_dir_aeeg, '/tmp/Data_nexus_aeeg',
                                   n_workers=args.cache_workers)

    # Cache npy files for support/query datasets (standard manifest, when provided).
    # Only downloads files referenced by test-split rows to avoid fetching the entire directory.
    data_dir_std = None
    if args.csv_aeeg_std:
        if args.data_archive_aeeg_std:
            data_dir_std = cache_npy_files_from_archive(
                args.data_archive_aeeg_std, '/tmp/Data_nexus_aeeg_std')
        elif args.data_dir_aeeg_std:
            std_filenames = (df[df['split'] == 'test']['npy_file_name']
                             .dropna().unique().tolist())
            print(f'Caching {len(std_filenames):,} standard npy files for test subjects...')
            data_dir_std = cache_npy_files_targeted(
                args.data_dir_aeeg_std, '/tmp/Data_nexus_aeeg_std',
                std_filenames, n_workers=args.cache_workers)
        else:
            print('[WARN] --csv-aeeg-std provided but neither --data-dir-aeeg-std nor '
                  '--data-archive-aeeg-std specified. Support/query will use '
                  '--data-dir-aeeg npy files, which may cause FileNotFoundError.')

    montage = CDAC_combine_montage()

    # Find all meta_init checkpoints
    all_files = list_gcs(args.fomaml_save_dir)
    ckpt_files = {
        os.path.basename(f).replace('meta_init_', '').replace('.ckpt', ''): f
        for f in all_files
        if os.path.basename(f).startswith('meta_init_') and f.endswith('.ckpt')
    }
    if not ckpt_files:
        print(f'No meta_init_*.ckpt files found in {args.fomaml_save_dir}')
        return
    print(f'Found checkpoints: {sorted(ckpt_files.keys())}')

    local_out = '/tmp/test_eval_results'
    os.makedirs(local_out, exist_ok=True)

    all_rows     = []
    all_seg_rows  = []   # per-annotation-event predictions (spike+baseline query windows)
    all_full_rows = []   # per-annotation-event predictions (full-recording query windows)

    # Identify the date column in test_support (used for dysrhythmia grade matching)
    _date_col = next((c for c in test_support.columns if 'date' in c.lower()), None)

    for strategy, ckpt_uri in sorted(ckpt_files.items()):
        inner_stages = _INNER_STAGES_MAP.get(strategy, 0)
        print(f'\n{"="*60}')
        print(f'Strategy: {strategy}  (inner_stages={inner_stages})')
        print(f'{"="*60}')

        local_ckpt = f'/tmp/meta_init_{strategy}.ckpt'
        download_from_gcs(ckpt_uri, local_ckpt)

        meta_model = SpikeNet2Temporal(
            lr=1e-3,
            pretrained_ckpt=local_ckpt,
            freeze_backbone=True,
        )
        meta_model = meta_model.to(device)
        meta_model.eval()

        completed = 0
        for subject in test_subjects:
            sup_df = test_support[test_support['subject'] == subject].reset_index(drop=True)
            qry_df = test_query[test_query['subject'] == subject].reset_index(drop=True)

            sup_events = sup_df.groupby('row')['spike'].first()
            qry_events = qry_df.groupby('row')['spike'].first()

            # Day-1 recording date (used later for dysrhythmia grade lookup)
            day1_date = None
            if _date_col:
                dates = sup_df[_date_col]
                if len(dates) > 0:
                    try:
                        day1_date = pd.to_datetime(dates.iloc[0]).date().isoformat()
                    except Exception:
                        day1_date = str(dates.iloc[0])

            # Full-recording query windows for this subject (may be None)
            full_qry_df = None
            if full_query_all is not None:
                full_qry_df = (full_query_all[full_query_all['subject'] == subject]
                               .reset_index(drop=True))
                if len(full_qry_df) == 0:
                    full_qry_df = None

            result = adapt_and_eval(
                meta_model, inner_stages, sup_df, qry_df,
                data_dir, montage,
                inner_lr=args.inner_lr,
                n_inner_steps=args.n_inner_steps,
                inner_batch_size=args.inner_batch_size,
                num_workers=args.num_workers,
                device=device,
                full_query_df=full_qry_df,
                data_dir_std=data_dir_std,
            )
            if result is None:
                print(f'  [SKIP] {subject}: empty dataset')
                continue
            metrics, preds, labels, query_row_ids, full_preds, full_labels, full_row_ids = result

            # Per-patient full-recording metrics (AUC + FAR at 80/90% sensitivity)
            full_metrics = _full_recording_metrics(full_preds, full_labels)

            all_rows.append({
                'subject':       subject,
                'strategy':      strategy,
                'day1_date':     day1_date,
                'n_support':     len(sup_events),
                'n_query':       len(qry_events),
                'n_support_pos': int(sup_events.sum()),
                'n_query_pos':   int(qry_events.sum()),
                **metrics,
                **full_metrics,
            })

            for row_id, pred, label in zip(query_row_ids, preds, labels):
                all_seg_rows.append({
                    'subject':       subject,
                    'strategy':      strategy,
                    'row':           row_id,
                    'npy_file_name': npy_lookup.get(row_id, ''),
                    'label':         int(label),
                    'pred_score':    float(pred),
                })
            if full_preds is not None:
                # Build row→original_label lookup so we can later filter N/A-only rows.
                _full_lbl = (full_qry_df.groupby('row', sort=False)['label'].first().to_dict()
                             if full_qry_df is not None and 'label' in full_qry_df.columns
                             else {})
                for row_id, pred, label in zip(full_row_ids, full_preds, full_labels):
                    all_full_rows.append({
                        'subject':        subject,
                        'strategy':       strategy,
                        'row':            row_id,
                        'npy_file_name':  full_npy_lookup.get(row_id, ''),
                        'original_label': _full_lbl.get(row_id, 'N/A'),
                        'label':          int(label),
                        'pred_score':     float(pred),
                    })

            completed += 1

            if completed % 10 == 0 or completed == len(test_subjects):
                mean_auc = np.nanmean([r['val_auc'] for r in all_rows if r['strategy'] == strategy])
                mean_gap = np.nanmean([r['val_score_gap'] for r in all_rows if r['strategy'] == strategy])
                print(f'  [{completed}/{len(test_subjects)}] {subject}: '
                      f'auc={metrics["val_auc"]:.3f}, gap={metrics["val_score_gap"]:.3f}  '
                      f'(mean: auc={mean_auc:.3f}, gap={mean_gap:.3f})')

        del meta_model
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if not all_rows:
        print('No results collected.')
        return

    result_df = pd.DataFrame(all_rows)
    local_csv_out = f'{local_out}/test_results.csv'
    result_df.to_csv(local_csv_out, index=False)
    upload_to_gcs(local_csv_out, args.save_dir.rstrip('/') + '/test_results.csv')

    # Per-annotation-event predictions (spike+baseline query windows)
    if all_seg_rows:
        seg_df = pd.DataFrame(all_seg_rows)
        local_seg_out = f'{local_out}/test_segment_preds.csv'
        seg_df.to_csv(local_seg_out, index=False)
        upload_to_gcs(local_seg_out, args.save_dir.rstrip('/') + '/test_segment_preds.csv')
        print(f'Saved {len(seg_df):,} per-segment predictions → test_segment_preds.csv')

    # Per-annotation-event predictions on full recordings (all annotation events, incl. N/A)
    full_seg_df = None
    if all_full_rows:
        full_seg_df = pd.DataFrame(all_full_rows)
        local_full_out = f'{local_out}/test_full_preds.csv'
        full_seg_df.to_csv(local_full_out, index=False)
        upload_to_gcs(local_full_out, args.save_dir.rstrip('/') + '/test_full_preds.csv')
        n_na_preds = (full_seg_df['label'] == 0).sum()
        n_spike_preds = (full_seg_df['label'] == 1).sum()
        print(f'Saved {len(full_seg_df):,} full-recording predictions → test_full_preds.csv '
              f'({n_spike_preds:,} spike, {n_na_preds:,} non-spike/N/A)')

        # N/A-only predictions: unlabeled segments between annotations (original_label == 'N/A')
        if 'original_label' in full_seg_df.columns:
            na_seg_df = full_seg_df[full_seg_df['original_label'] == 'N/A'].reset_index(drop=True)
            local_na_out = f'{local_out}/test_na_preds.csv'
            na_seg_df.to_csv(local_na_out, index=False)
            upload_to_gcs(local_na_out, args.save_dir.rstrip('/') + '/test_na_preds.csv')
            print(f'Saved {len(na_seg_df):,} N/A-only predictions → test_na_preds.csv')

    _make_test_plots(result_df, local_out, args.save_dir)
    if full_seg_df is not None:
        _make_far_plots(full_seg_df, local_out, args.save_dir)

    print('\n=== TEST EVALUATION SUMMARY ===')
    print(result_df.groupby('strategy')[['val_auc', 'val_score_gap', 'query_loss']]
          .agg(['mean', 'median', 'std']).round(4).to_string())


if __name__ == '__main__':
    main()
