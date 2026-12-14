#!/usr/bin/env python3
"""
finetune_FOMAML_nexus.py

First-Order MAML (FOMAML) meta-training for SpikeNet2Temporal.

Multi-GPU behaviour
-------------------
* If n_strategies >= n_gpus: each strategy runs on one GPU (round-robin).
* If n_gpus > n_strategies: extra GPUs are split across strategies.
  Inside each strategy, the patient mini-batch is distributed across assigned
  GPUs via persistent subprocess workers (one per GPU, kept alive for the whole
  run). Threading was tried first but the Python GIL serialises data loading and
  GPU model copies, limiting speedup to <1.5x. Process workers bypass the GIL:
  each runs its own DataLoader with num_workers=2, achieving near-linear scaling.

State-dict transfer between outer process and workers uses numpy arrays (much
faster to pickle than torch tensors — no extra metadata overhead).

Meta-validation & early stopping
---------------------------------
A fraction of meta-train patients (--meta-val-fraction, default 0.15) is held
out from the outer loop. After every epoch the meta-init is adapted on each
meta-val patient's Day-1 support and evaluated on Day-2+ query. Three best
checkpoints are saved independently: best meta-val focal loss (_best_loss.ckpt),
best meta-val AUC (_best_auc.ckpt), best meta-val score gap (_best_gap.ckpt).
Early stopping patience is controlled by focal loss (minimize); training stops
when loss does not improve for --meta-val-patience epochs (default 10; set to
0 to disable).

Example: 4 GPUs, 1 strategy  → strategy uses GPUs [0,1,2,3] simultaneously.
         4 GPUs, 2 strategies → strat-0 uses [0,1], strat-1 uses [2,3].
         4 GPUs, 4 strategies → each strategy uses one GPU.
"""

import copy
import faulthandler
faulthandler.enable()

import matplotlib
matplotlib.use('Agg')

import argparse
import gc
import io
import os
import random
import sys
import time
import concurrent.futures
import torch.multiprocessing as mp
from collections import namedtuple
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from google.cloud import storage
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from sleeplib.Resnet_15.model import SpikeNet2Temporal
from sleeplib.Resnet_15.losses import WeightedFocalLoss
from sleeplib.datasets import TemporalWindowDataset
from sleeplib.montages import CDAC_combine_montage


# ── Strategy definitions ───────────────────────────────────────────────────────
StrategyConfig = namedtuple('StrategyConfig', ['inner_stages', 'outer_stages'])

STRATEGY_MAP = {
    'last1':      StrategyConfig(inner_stages=1,  outer_stages=1),
    'last2':      StrategyConfig(inner_stages=2,  outer_stages=2),
    'all':        StrategyConfig(inner_stages=-1, outer_stages=-1),
    'anil':       StrategyConfig(inner_stages=0,  outer_stages=-1),
    'anil_last1': StrategyConfig(inner_stages=1,  outer_stages=-1),
    'head':       StrategyConfig(inner_stages=0,  outer_stages=0),
}


# ── GCS helpers ────────────────────────────────────────────────────────────────

def _parse_gcs_uri(gcs_uri: str):
    parts = gcs_uri.replace('gs://', '').split('/', 1)
    return parts[0], parts[1]


def download_from_gcs(gcs_uri: str, local_path: str) -> None:
    bucket_name, blob_name = _parse_gcs_uri(gcs_uri)
    storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(local_path)
    print(f'Downloaded {gcs_uri} → {local_path}')


def upload_to_gcs(local_path: str, gcs_uri: str) -> None:
    bucket_name, blob_name = _parse_gcs_uri(gcs_uri)
    storage.Client().bucket(bucket_name).blob(blob_name).upload_from_filename(local_path)
    print(f'Uploaded {local_path} → {gcs_uri}')


def cache_npy_files(gcs_dir: str, local_dir: str, n_workers: int = 64) -> str:
    os.makedirs(local_dir, exist_ok=True)
    done_flag = local_dir.rstrip('/') + '/.downloaded'
    if os.path.exists(done_flag):
        print(f'[cache] Already cached at {local_dir}')
        return local_dir.rstrip('/') + '/'
    bucket_name, prefix = _parse_gcs_uri(gcs_dir)
    client = storage.Client()
    blobs = [b for b in client.list_blobs(bucket_name, prefix=prefix.rstrip('/') + '/')
             if b.name.endswith('.npy')]
    print(f'[cache] {gcs_dir}  →  {local_dir}  ({len(blobs):,} files)')
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(lambda b: b.download_to_filename(
            os.path.join(local_dir, os.path.basename(b.name))), blobs))
    print(f'[cache] Done in {time.time() - t0:.0f}s')
    open(done_flag, 'w').close()
    return local_dir.rstrip('/') + '/'


def cache_npy_files_from_archive(gcs_archive: str, local_dir: str) -> str:
    import tarfile
    os.makedirs(local_dir, exist_ok=True)
    done_flag = local_dir.rstrip('/') + '/.extracted'
    if os.path.exists(done_flag):
        print(f'[cache] Already extracted at {local_dir}')
        return local_dir.rstrip('/') + '/'
    local_tar = f'/tmp/_archive_{os.path.basename(local_dir.rstrip("/"))}.tar.gz'
    download_from_gcs(gcs_archive, local_tar)
    with tarfile.open(local_tar, 'r:gz') as tar:
        tar.extractall(path=local_dir)
    os.remove(local_tar)
    open(done_flag, 'w').close()
    return local_dir.rstrip('/') + '/'


# ── Loss and metric helpers ────────────────────────────────────────────────────

def _compute_loss(model, x, y, focal_loss, focal_alpha):
    y = y.view(-1, 1).float()
    out = model(x)
    loss_fn = WeightedFocalLoss(alpha=focal_alpha) if focal_loss else nn.BCEWithLogitsLoss()
    return loss_fn(out, y)


def _compute_metrics(preds, labels):
    try:
        auc = float(roc_auc_score(labels, preds)) if len(np.unique(labels)) >= 2 else float('nan')
    except Exception:
        auc = float('nan')
    pos, neg = labels == 1, labels == 0
    score_gap = float(preds[pos].mean() - preds[neg].mean()) if pos.any() and neg.any() else float('nan')
    return auc, score_gap


# ── Strategy / unfreeze helpers ────────────────────────────────────────────────

def _unfreeze_outer(model, outer_stages):
    if outer_stages < 0:
        for p in model.backbone.parameters():
            p.requires_grad = True
    elif outer_stages > 0:
        total = len(model.backbone.stage_list)
        start = max(0, total - outer_stages)
        for i in range(start, total):
            for p in model.backbone.stage_list[i].parameters():
                p.requires_grad = True


def _get_inner_params(fast_model, inner_stages):
    head_params = list(fast_model.temporal_head.parameters())
    if inner_stages == 0:
        return head_params
    if inner_stages < 0:
        return [p for p in fast_model.parameters() if p.requires_grad]
    total = len(fast_model.backbone.stage_list)
    start = max(0, total - inner_stages)
    backbone_inner = []
    for i in range(start, total):
        backbone_inner.extend(fast_model.backbone.stage_list[i].parameters())
    return backbone_inner + head_params


def build_meta_model(local_ckpt, outer_lr, cfg, focal_loss, focal_alpha,
                     backbone_lr_factor, weight_decay, device):
    model = SpikeNet2Temporal(
        lr=outer_lr,
        pretrained_ckpt=local_ckpt,
        freeze_backbone=True,
        Focal_loss=focal_loss,
        focal_alpha=focal_alpha,
    )
    _unfreeze_outer(model, cfg.outer_stages)
    model = model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f'  Outer trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)')

    head_params    = list(model.temporal_head.parameters())
    head_ids       = {id(p) for p in head_params}
    backbone_outer = [p for p in model.backbone.parameters()
                      if p.requires_grad and id(p) not in head_ids]

    param_groups = [{'params': head_params, 'lr': outer_lr}]
    if backbone_outer:
        param_groups.append({'params': backbone_outer, 'lr': outer_lr * backbone_lr_factor})

    outer_opt = torch.optim.Adam(param_groups, lr=outer_lr, weight_decay=weight_decay)
    return model, outer_opt


# ── Snapshot helpers ───────────────────────────────────────────────────────────

def _snapshot_to_numpy(model):
    """Serialise model state_dict as numpy arrays — much faster to pickle than tensors."""
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def _numpy_to_state_dict(snapshot_np):
    return {k: torch.from_numpy(v.copy()) for k, v in snapshot_np.items()}


# ── Patient chunk processing (runs inside a worker process) ───────────────────

def _fomaml_patient_chunk(
    chunk,              # list of (subject, support_df, query_df)
    device,
    outer_stages,
    inner_stages,
    data_dir,
    montage,
    inner_lr,
    n_inner_steps,
    inner_batch_size,
    focal_loss,
    focal_alpha,
    snapshot_np,        # dict of numpy arrays — the current meta_model weights
    dl_num_workers=2,   # DataLoader workers; use 2 inside a subprocess
):
    """Process a chunk of patients on one device.  Returns (cpu_grads, n_contributed, metrics)."""
    pin = device.type == 'cuda'

    # Build local model from snapshot (avoids deepcopy of GPU tensors)
    local = SpikeNet2Temporal(lr=1e-3, freeze_backbone=True)
    _unfreeze_outer(local, outer_stages)
    local.load_state_dict(_numpy_to_state_dict(snapshot_np), strict=True)
    local = local.to(device)
    local.zero_grad()

    n_contributed = 0
    chunk_metrics = []

    for subject, support_df, query_df in chunk:
        support_ds = TemporalWindowDataset(support_df, data_dir, montage=montage)
        query_ds   = TemporalWindowDataset(query_df,   data_dir, montage=montage)
        if len(support_ds) == 0 or len(query_ds) == 0:
            continue

        eff_sup_bs = min(inner_batch_size, len(support_ds))
        eff_qry_bs = min(inner_batch_size, len(query_ds))
        support_dl = DataLoader(support_ds, batch_size=eff_sup_bs, shuffle=True,
                                num_workers=dl_num_workers, pin_memory=pin, drop_last=False)
        query_dl   = DataLoader(query_ds, batch_size=eff_qry_bs, shuffle=False,
                                num_workers=dl_num_workers, pin_memory=pin)

        # Inner adaptation: clone local model using CUDA tensor clone (releases GIL)
        fast_sd = {k: v.detach().clone() for k, v in local.state_dict().items()}
        fast = SpikeNet2Temporal(lr=1e-3, freeze_backbone=True).to(device)
        _unfreeze_outer(fast, outer_stages)
        fast.load_state_dict(fast_sd, strict=True)
        fast.train()

        inner_params = _get_inner_params(fast, inner_stages)
        inner_opt    = torch.optim.SGD(inner_params, lr=inner_lr)

        for _ in range(n_inner_steps):
            for x, y in support_dl:
                x, y = x.to(device, non_blocking=pin), y.to(device, non_blocking=pin)
                inner_opt.zero_grad()
                _compute_loss(fast, x, y, focal_loss, focal_alpha).backward()
                inner_opt.step()

        # Query loss → accumulate FOMAML gradients onto local
        fast.train()
        fast.zero_grad()
        all_preds, all_labels = [], []
        total_query_loss = 0.0
        n_qb = len(query_dl)

        for x, y in query_dl:
            x, y = x.to(device, non_blocking=pin), y.to(device, non_blocking=pin)
            q_loss = _compute_loss(fast, x, y, focal_loss, focal_alpha)
            total_query_loss += q_loss.item()
            (q_loss / n_qb).backward()
            with torch.no_grad():
                all_preds.append(torch.sigmoid(fast(x)).cpu().numpy().ravel())
            all_labels.append(y.cpu().numpy().ravel())

        for local_p, fast_p in zip(local.parameters(), fast.parameters()):
            if fast_p.grad is not None:
                if local_p.grad is None:
                    local_p.grad = fast_p.grad.detach().clone()
                else:
                    local_p.grad.add_(fast_p.grad.detach())

        n_contributed += 1
        preds  = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        auc, score_gap = _compute_metrics(preds, labels)
        chunk_metrics.append({
            'subject':       subject,
            'query_loss':    total_query_loss / max(1, n_qb),
            'val_auc':       auc,
            'val_score_gap': score_gap,
        })

        del fast, fast_sd
        gc.collect()

    # Pull accumulated gradients back to CPU as numpy for fast pickle transfer
    cpu_grads = {}
    if n_contributed > 0:
        for name, p in local.named_parameters():
            if p.grad is not None:
                cpu_grads[name] = p.grad.detach().cpu().numpy()

    del local
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return cpu_grads, n_contributed, chunk_metrics


# ── Persistent GPU worker process ──────────────────────────────────────────────

def _gpu_worker_process(gpu_id, in_q, out_q):
    """Long-lived subprocess pinned to one GPU.

    Receives (seq_id, snapshot_np, chunk) tasks from in_q.
    Sends (seq_id, cpu_grads_np, n_contributed, metrics) results to out_q.
    Terminates on sentinel None.
    """
    faulthandler.enable()
    device  = torch.device(f'cuda:{gpu_id}')
    montage = CDAC_combine_montage()

    # Drain task queue; outer_stages/inner_stages/args set per message
    while True:
        item = in_q.get()
        if item is None:
            break
        try:
            (seq_id, snapshot_np, chunk,
             outer_stages, inner_stages, data_dir,
             inner_lr, n_inner_steps, inner_batch_size,
             focal_loss, focal_alpha) = item

            cpu_grads_np, n_contr, metrics = _fomaml_patient_chunk(
                chunk, device, outer_stages, inner_stages,
                data_dir, montage,
                inner_lr, n_inner_steps, inner_batch_size,
                focal_loss, focal_alpha,
                snapshot_np, dl_num_workers=0,
            )
            out_q.put((seq_id, 'ok', cpu_grads_np, n_contr, metrics))
        except Exception as exc:
            import traceback
            out_q.put((seq_id, 'error', str(exc), traceback.format_exc()))


# ── Meta-validation (no outer gradient) ───────────────────────────────────────

def evaluate_meta_val(meta_model, meta_val_patients, cfg, data_dir, montage,
                      inner_lr, n_inner_steps, inner_batch_size,
                      focal_loss, focal_alpha, device):
    """Adapt meta-init on each val patient's Day-1 support, eval on Day-2+.

    No outer gradient is computed — meta_model stays unchanged.
    Returns per-patient rows (query_loss, val_auc, val_score_gap) plus aggregates.
    Patience / early stopping is driven by mean_query_loss (minimize).
    """
    meta_model.eval()
    snapshot_np = _snapshot_to_numpy(meta_model)
    all_aucs, all_gaps, all_losses, patient_rows = [], [], [], []
    pin = device.type == 'cuda'
    q_loss_fn = WeightedFocalLoss(alpha=focal_alpha) if focal_loss else nn.BCEWithLogitsLoss()

    for patient in meta_val_patients:
        support_ds = TemporalWindowDataset(patient['support_df'], data_dir, montage=montage)
        query_ds   = TemporalWindowDataset(patient['query_df'],   data_dir, montage=montage)
        if len(support_ds) == 0 or len(query_ds) == 0:
            continue

        # Build adapted copy on primary device (sequential, single GPU)
        fast = SpikeNet2Temporal(lr=1e-3, freeze_backbone=True).to(device)
        _unfreeze_outer(fast, cfg.outer_stages)
        fast.load_state_dict(_numpy_to_state_dict(snapshot_np), strict=True)
        fast.train()

        inner_params = _get_inner_params(fast, cfg.inner_stages)
        inner_opt    = torch.optim.SGD(inner_params, lr=inner_lr)

        eff_bs = min(inner_batch_size, len(support_ds))
        sup_dl = DataLoader(support_ds, batch_size=eff_bs, shuffle=True,
                            num_workers=0, pin_memory=pin, drop_last=False)
        for _ in range(n_inner_steps):
            for x, y in sup_dl:
                x, y = x.to(device), y.to(device)
                inner_opt.zero_grad()
                _compute_loss(fast, x, y, focal_loss, focal_alpha).backward()
                inner_opt.step()

        fast.eval()
        eff_qbs = min(inner_batch_size, len(query_ds))
        qry_dl  = DataLoader(query_ds, batch_size=eff_qbs, shuffle=False,
                             num_workers=0, pin_memory=pin)
        all_preds, all_labels = [], []
        total_p_loss, n_loss_batches = 0.0, 0
        with torch.no_grad():
            for x, y in qry_dl:
                x, y = x.to(device), y.to(device)
                out = fast(x)   # single forward pass — reused for both loss and sigmoid
                total_p_loss  += q_loss_fn(out, y.view(-1, 1).float()).item()
                n_loss_batches += 1
                all_preds.append(torch.sigmoid(out).cpu().numpy().ravel())
                all_labels.append(y.cpu().numpy().ravel())

        p_loss = total_p_loss / max(1, n_loss_batches)
        all_losses.append(p_loss)

        p_auc, p_gap = float('nan'), float('nan')
        if all_preds:
            preds  = np.concatenate(all_preds)
            labels = np.concatenate(all_labels)
            p_auc, p_gap = _compute_metrics(preds, labels)
            if not np.isnan(p_auc):  all_aucs.append(p_auc)
            if not np.isnan(p_gap):  all_gaps.append(p_gap)
        patient_rows.append({
            'subject':       patient['subject'],
            'query_loss':    p_loss,
            'val_auc':       p_auc,
            'val_score_gap': p_gap,
            'n_support':     patient.get('n_support'),
            'n_query':       patient.get('n_query'),
            'n_support_pos': patient.get('n_support_pos'),
            'n_query_pos':   patient.get('n_query_pos'),
        })

        del fast
        gc.collect()

    meta_model.train()
    return {
        'mean_auc':        float(np.mean(all_aucs))   if all_aucs   else float('nan'),
        'mean_gap':        float(np.mean(all_gaps))   if all_gaps   else float('nan'),
        'mean_query_loss': float(np.mean(all_losses)) if all_losses else float('nan'),
        'n_patients':      len(all_losses),
        'patient_rows':    patient_rows,
    }


# ── FOMAML outer step ──────────────────────────────────────────────────────────

def fomaml_outer_step(
    meta_model,
    outer_opt,
    mini_batch,
    inner_stages,
    outer_stages,
    data_dir,
    montage,
    inner_lr,
    n_inner_steps,
    inner_batch_size,
    focal_loss,
    focal_alpha,
    num_workers,
    devices,
    # Persistent worker queues (set when multi-GPU process workers are running)
    in_queues=None,     # list of mp.Queue, one per GPU worker
    out_queue=None,     # single mp.Queue for all results
):
    outer_opt.zero_grad()
    primary = next(meta_model.parameters()).device

    # ── Multi-GPU path: dispatch to persistent worker processes ───────────────
    if in_queues is not None and len(in_queues) > 1:
        n_dev = len(in_queues)
        chunks = [mini_batch[i::n_dev] for i in range(n_dev)]

        snapshot_np = _snapshot_to_numpy(meta_model)
        common_args = (outer_stages, inner_stages, data_dir,
                       inner_lr, n_inner_steps, inner_batch_size,
                       focal_loss, focal_alpha)

        for seq_id, (q, chunk) in enumerate(zip(in_queues, chunks)):
            if chunk:
                q.put((seq_id, snapshot_np, chunk, *common_args))

        all_metrics   = []
        total_contr   = 0
        n_sent = sum(1 for c in chunks if c)

        for _ in range(n_sent):
            item = out_queue.get()
            seq_id = item[0]
            if item[1] == 'error':
                print(f'[worker {seq_id}] ERROR: {item[2]}\n{item[3]}')
                continue
            _, _, cpu_grads_np, n_contr, metrics = item
            if n_contr == 0:
                continue
            for name, p in meta_model.named_parameters():
                if name in cpu_grads_np:
                    g = torch.from_numpy(cpu_grads_np[name]).to(primary)
                    if p.grad is None:
                        p.grad = g
                    else:
                        p.grad.add_(g)
            total_contr += n_contr
            all_metrics.extend(metrics)

        if total_contr > 0:
            for p in meta_model.parameters():
                if p.grad is not None:
                    p.grad.div_(total_contr)
            outer_opt.step()

        return all_metrics

    # ── Single-GPU path: sequential ───────────────────────────────────────────
    device  = devices[0] if devices else primary
    pin     = device.type == 'cuda'
    snapshot_np = _snapshot_to_numpy(meta_model)

    patient_metrics = []
    n_contributed   = 0

    for subject, support_df, query_df in mini_batch:
        support_ds = TemporalWindowDataset(support_df, data_dir, montage=montage)
        query_ds   = TemporalWindowDataset(query_df,   data_dir, montage=montage)
        if len(support_ds) == 0 or len(query_ds) == 0:
            continue

        eff_sup_bs = min(inner_batch_size, len(support_ds))
        eff_qry_bs = min(inner_batch_size, len(query_ds))
        support_dl = DataLoader(support_ds, batch_size=eff_sup_bs, shuffle=True,
                                num_workers=num_workers, pin_memory=pin, drop_last=False)
        query_dl   = DataLoader(query_ds, batch_size=eff_qry_bs, shuffle=False,
                                num_workers=num_workers, pin_memory=pin)

        fast_sd = {k: v.detach().clone() for k, v in meta_model.state_dict().items()}
        fast = SpikeNet2Temporal(lr=1e-3, freeze_backbone=True).to(device)
        _unfreeze_outer(fast, outer_stages)
        fast.load_state_dict(fast_sd, strict=True)
        fast.train()

        inner_params = _get_inner_params(fast, inner_stages)
        inner_opt    = torch.optim.SGD(inner_params, lr=inner_lr)

        for _ in range(n_inner_steps):
            for x, y in support_dl:
                x, y = x.to(device), y.to(device)
                inner_opt.zero_grad()
                _compute_loss(fast, x, y, focal_loss, focal_alpha).backward()
                inner_opt.step()

        fast.train()
        fast.zero_grad()
        all_preds, all_labels = [], []
        total_query_loss = 0.0
        n_qb = len(query_dl)

        for x, y in query_dl:
            x, y = x.to(device), y.to(device)
            q_loss = _compute_loss(fast, x, y, focal_loss, focal_alpha)
            total_query_loss += q_loss.item()
            (q_loss / n_qb).backward()
            with torch.no_grad():
                all_preds.append(torch.sigmoid(fast(x)).cpu().numpy().ravel())
            all_labels.append(y.cpu().numpy().ravel())

        n_contributed += 1
        for meta_p, fast_p in zip(meta_model.parameters(), fast.parameters()):
            if fast_p.grad is not None:
                if meta_p.grad is None:
                    meta_p.grad = fast_p.grad.detach().clone()
                else:
                    meta_p.grad.add_(fast_p.grad.detach())

        preds  = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        auc, score_gap = _compute_metrics(preds, labels)
        patient_metrics.append({
            'subject':       subject,
            'query_loss':    total_query_loss / max(1, n_qb),
            'val_auc':       auc,
            'val_score_gap': score_gap,
        })

        del fast, fast_sd
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if n_contributed > 0:
        for p in meta_model.parameters():
            if p.grad is not None:
                p.grad.div_(n_contributed)
        outer_opt.step()

    return patient_metrics


# ── Per-strategy training (top-level for ProcessPoolExecutor) ─────────────────

def _strategy_worker(job: dict) -> dict:
    """Runs full FOMAML meta-training for one strategy on assigned GPUs."""
    strategy      = job['strategy']
    gpu_ids       = job['gpu_ids']
    args          = job['args']
    meta_train    = job['meta_train_patients']
    meta_val      = job['meta_val_patients']
    patient_meta  = {p['subject']: p for p in meta_train + meta_val}
    data_dir      = job['data_dir']
    local_ckpt    = job['local_ckpt']
    local_results = job['local_results']
    save_dir      = job['save_dir']

    if torch.cuda.is_available() and gpu_ids[0] >= 0:
        primary_device = torch.device(f'cuda:{gpu_ids[0]}')
        devices = [torch.device(f'cuda:{gid}') for gid in gpu_ids]
    else:
        primary_device = torch.device('cpu')
        devices = [primary_device]

    tag = f'[{strategy}|GPU{"&".join(str(g) for g in gpu_ids)}]'
    n_meta_val = len(meta_val)
    print(f'{tag} Starting — {len(devices)} GPU(s): {devices} | '
          f'meta-train: {len(meta_train)} | meta-val: {n_meta_val}')

    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    cfg     = STRATEGY_MAP[strategy]
    montage = CDAC_combine_montage()

    meta_model, outer_opt = build_meta_model(
        local_ckpt, args.outer_lr, cfg,
        args.focal_loss, args.focal_loss_alpha,
        args.backbone_lr_factor, args.weight_decay,
        primary_device,
    )

    scheduler = None
    if args.cosine_schedule:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            outer_opt, T_max=args.meta_epochs, eta_min=args.outer_lr * 0.01
        )
        print(f'{tag} Cosine LR: {args.outer_lr:.2e} → {args.outer_lr * 0.01:.2e}')

    n_steps_per_epoch = max(1, (len(meta_train) + args.patients_per_step - 1)
                            // args.patients_per_step)
    print(f'{tag} {len(meta_train)} train patients | {n_steps_per_epoch} steps/epoch '
          f'| {args.meta_epochs} epochs')

    # ── Start persistent GPU worker processes ─────────────────────────────────
    use_workers = len(devices) > 1 and primary_device.type == 'cuda'
    in_queues  = None
    out_queue_mp = None
    worker_procs = []

    if use_workers:
        ctx = mp.get_context('spawn')
        in_queues    = [ctx.Queue(maxsize=2) for _ in devices]
        out_queue_mp = ctx.Queue()
        for gid, in_q in zip(gpu_ids, in_queues):
            p = ctx.Process(
                target=_gpu_worker_process,
                args=(gid, in_q, out_queue_mp),
                daemon=False,  # must be non-daemon to spawn DataLoader workers
            )
            p.start()
            worker_procs.append(p)
        print(f'{tag} Started {len(worker_procs)} persistent GPU worker processes.')

    epoch_rows         = []
    patient_rows       = []
    metaval_pt_rows    = []
    best_meta_val_auc  = float('-inf')
    best_meta_val_gap  = float('-inf')
    best_meta_val_loss = float('inf')
    patience_counter   = 0
    best_auc_ckpt_path  = f'{local_results}/meta_init_{strategy}_best_auc.ckpt'
    best_gap_ckpt_path  = f'{local_results}/meta_init_{strategy}_best_gap.ckpt'
    best_loss_ckpt_path = f'{local_results}/meta_init_{strategy}_best_loss.ckpt'

    try:
        for epoch in range(args.meta_epochs):
            t0 = time.time()
            shuffled = list(meta_train)
            random.shuffle(shuffled)
            epoch_patient_metrics = []

            for step_start in range(0, len(shuffled), args.patients_per_step):
                mini_batch_dicts = shuffled[step_start: step_start + args.patients_per_step]
                mini_batch = [(p['subject'], p['support_df'], p['query_df'])
                              for p in mini_batch_dicts]

                step_metrics = fomaml_outer_step(
                    meta_model, outer_opt, mini_batch,
                    inner_stages=cfg.inner_stages,
                    outer_stages=cfg.outer_stages,
                    data_dir=data_dir,
                    montage=montage,
                    inner_lr=args.inner_lr,
                    n_inner_steps=args.n_inner_steps,
                    inner_batch_size=args.inner_batch_size,
                    focal_loss=args.focal_loss,
                    focal_alpha=args.focal_loss_alpha,
                    num_workers=args.num_workers,
                    devices=devices,
                    in_queues=in_queues,
                    out_queue=out_queue_mp,
                )
                epoch_patient_metrics.extend(step_metrics)

            if scheduler is not None:
                scheduler.step()

            # ── Meta-validation ──────────────────────────────────────────────
            meta_val_result = None
            if meta_val and args.meta_val_patience > 0:
                meta_val_result = evaluate_meta_val(
                    meta_model, meta_val, cfg, data_dir, montage,
                    args.inner_lr, args.n_inner_steps, args.inner_batch_size,
                    args.focal_loss, args.focal_loss_alpha, primary_device,
                )
                for pr in meta_val_result.get('patient_rows', []):
                    metaval_pt_rows.append({'outer_epoch': epoch, 'strategy': strategy, **pr})

            for row in epoch_patient_metrics:
                subj = row['subject']
                meta = patient_meta.get(subj, {})
                patient_rows.append({
                    'outer_epoch':   epoch,
                    'strategy':      strategy,
                    **row,
                    'n_support':     meta.get('n_support',     None),
                    'n_query':       meta.get('n_query',       None),
                    'n_support_pos': meta.get('n_support_pos', None),
                    'n_query_pos':   meta.get('n_query_pos',   None),
                })

            if epoch_patient_metrics:
                ql   = [r['query_loss']    for r in epoch_patient_metrics if not np.isnan(r['query_loss'])]
                aucs = [r['val_auc']       for r in epoch_patient_metrics if not np.isnan(r.get('val_auc', float('nan')))]
                gaps = [r['val_score_gap'] for r in epoch_patient_metrics if not np.isnan(r.get('val_score_gap', float('nan')))]
                epoch_row = {
                    'outer_epoch':        epoch,
                    'strategy':           strategy,
                    'mean_query_loss':    float(np.mean(ql))   if ql   else float('nan'),
                    'mean_val_auc':       float(np.mean(aucs)) if aucs else float('nan'),
                    'mean_val_score_gap': float(np.mean(gaps)) if gaps else float('nan'),
                    'n_patients':         len(epoch_patient_metrics),
                    'meta_val_auc':       meta_val_result['mean_auc']        if meta_val_result else float('nan'),
                    'meta_val_gap':       meta_val_result['mean_gap']        if meta_val_result else float('nan'),
                    'meta_val_loss':      meta_val_result['mean_query_loss'] if meta_val_result else float('nan'),
                }
                epoch_rows.append(epoch_row)

                current_lr = outer_opt.param_groups[0]['lr']
                elapsed    = time.time() - t0
                mv_str = (f' | mv_loss={meta_val_result["mean_query_loss"]:.4f}'
                          f' mv_auc={meta_val_result["mean_auc"]:.3f}'
                          f' mv_gap={meta_val_result["mean_gap"]:.3f}'
                          if meta_val_result else '')
                print(f'{tag} Epoch {epoch + 1:3d}/{args.meta_epochs} | '
                      f'loss={epoch_row["mean_query_loss"]:.4f} | '
                      f'auc={epoch_row["mean_val_auc"]:.3f} | '
                      f'gap={epoch_row["mean_val_score_gap"]:.3f} | '
                      f'lr={current_lr:.2e}{mv_str} | {elapsed:.0f}s')

            # ── Checkpointing & early stopping (patience on meta-val loss) ──────
            if meta_val_result and args.meta_val_patience > 0:
                mv_auc  = meta_val_result['mean_auc']
                mv_gap  = meta_val_result['mean_gap']
                mv_loss = meta_val_result['mean_query_loss']
                ckpt_base = {'state_dict': meta_model.state_dict(),
                             'strategy': strategy, 'epoch': epoch, 'args': vars(args)}

                if not np.isnan(mv_auc) and mv_auc > best_meta_val_auc:
                    best_meta_val_auc = mv_auc
                    torch.save({**ckpt_base, 'meta_val_auc': mv_auc}, best_auc_ckpt_path)
                    print(f'{tag} ✓ Best meta-val AUC={mv_auc:.4f} (epoch {epoch+1})')

                if not np.isnan(mv_gap) and mv_gap > best_meta_val_gap:
                    best_meta_val_gap = mv_gap
                    torch.save({**ckpt_base, 'meta_val_gap': mv_gap}, best_gap_ckpt_path)
                    print(f'{tag} ✓ Best meta-val gap={mv_gap:.4f} (epoch {epoch+1})')

                # Patience is driven by focal loss (minimize)
                if not np.isnan(mv_loss) and mv_loss < best_meta_val_loss:
                    best_meta_val_loss = mv_loss
                    patience_counter   = 0
                    torch.save({**ckpt_base, 'meta_val_loss': mv_loss}, best_loss_ckpt_path)
                    print(f'{tag} ✓ Best meta-val loss={mv_loss:.4f} (epoch {epoch+1}) — patience reset.')
                else:
                    patience_counter += 1
                    if patience_counter >= args.meta_val_patience:
                        print(f'{tag} Early stop at epoch {epoch+1} '
                              f'(meta-val loss no improvement for {args.meta_val_patience} epochs).')
                        break

    finally:
        # Shut down worker processes cleanly
        if use_workers:
            for q in in_queues:
                q.put(None)
            for p in worker_procs:
                p.join(timeout=30)
                if p.is_alive():
                    p.terminate()

    # Save final checkpoint
    final_ckpt_path = f'{local_results}/meta_init_{strategy}.ckpt'
    torch.save({'state_dict': meta_model.state_dict(),
                'strategy':   strategy,
                'args':       vars(args)},
               final_ckpt_path)
    upload_to_gcs(final_ckpt_path, save_dir.rstrip('/') + f'/meta_init_{strategy}.ckpt')

    # Upload best checkpoints (one per criterion)
    for local_p, remote_suffix in [
        (best_auc_ckpt_path,  f'meta_init_{strategy}_best_auc.ckpt'),
        (best_gap_ckpt_path,  f'meta_init_{strategy}_best_gap.ckpt'),
        (best_loss_ckpt_path, f'meta_init_{strategy}_best_loss.ckpt'),
    ]:
        if os.path.exists(local_p):
            upload_to_gcs(local_p, save_dir.rstrip('/') + '/' + remote_suffix)

    print(f'{tag} Saved checkpoints.')

    # Upload per-strategy CSVs
    ep_df = pd.DataFrame(epoch_rows)
    pt_df = pd.DataFrame(patient_rows)
    ep_df.to_csv(f'{local_results}/per_epoch_metrics_{strategy}.csv',   index=False)
    pt_df.to_csv(f'{local_results}/per_patient_metrics_{strategy}.csv', index=False)
    upload_to_gcs(f'{local_results}/per_epoch_metrics_{strategy}.csv',
                  save_dir.rstrip('/') + f'/per_epoch_metrics_{strategy}.csv')
    upload_to_gcs(f'{local_results}/per_patient_metrics_{strategy}.csv',
                  save_dir.rstrip('/') + f'/per_patient_metrics_{strategy}.csv')

    if metaval_pt_rows:
        mv_pt_df = pd.DataFrame(metaval_pt_rows)
        mv_pt_df.to_csv(f'{local_results}/per_patient_metaval_metrics_{strategy}.csv', index=False)
        upload_to_gcs(f'{local_results}/per_patient_metaval_metrics_{strategy}.csv',
                      save_dir.rstrip('/') + f'/per_patient_metaval_metrics_{strategy}.csv')

    del meta_model, outer_opt
    gc.collect()
    if primary_device.type == 'cuda':
        torch.cuda.empty_cache()

    return {'strategy': strategy, 'epoch_rows': epoch_rows, 'patient_rows': patient_rows,
            'metaval_pt_rows': metaval_pt_rows}


# ── Plots ──────────────────────────────────────────────────────────────────────

def _make_plots(epoch_df, patient_df, out_dir, save_gcs):
    os.makedirs(out_dir, exist_ok=True)
    strategies = [s for s in ['anil', 'anil_last1', 'last2', 'last1', 'all', 'head']
                  if s in epoch_df['strategy'].unique()]
    colors = {
        'anil': '#2ecc71', 'anil_last1': '#27ae60', 'last2': '#e74c3c',
        'last1': '#8e44ad', 'all': '#e67e22', 'head': '#95a5a6',
    }

    # Convergence: meta-train metrics + meta-val AUC overlay
    has_meta_val = 'meta_val_auc' in epoch_df.columns and epoch_df['meta_val_auc'].notna().any()
    n_rows = 4 if has_meta_val else 3
    metric_rows = [
        ('mean_query_loss',    'Mean query loss',                  None),
        ('mean_val_auc',       'Mean Val AUC (meta-train)',        None),
        ('mean_val_score_gap', 'Mean Val score gap (μ_pos−μ_neg)', 0.0),
    ]
    if has_meta_val:
        metric_rows.append(('meta_val_auc', 'Meta-val AUC (held-out)', None))

    fig, axes = plt.subplots(n_rows, 1, figsize=(9, 4 * n_rows), sharex=True)
    for ax, (col, ylabel, hline) in zip(axes, metric_rows):
        for strat in strategies:
            sub = epoch_df[epoch_df['strategy'] == strat].sort_values('outer_epoch')
            ax.plot(sub['outer_epoch'], sub[col], label=strat,
                    color=colors.get(strat, 'grey'), linewidth=2)
        if hline is not None:
            ax.axhline(hline, color='red', linestyle='--', linewidth=0.9, alpha=0.6)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel('Outer epoch')
    fig.suptitle('FOMAML meta-training convergence', fontsize=13)
    fig.tight_layout()
    p = f'{out_dir}/convergence.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    upload_to_gcs(p, save_gcs.rstrip('/') + '/convergence.png')

    # Per-patient curves
    n_strat = len(strategies)
    fig, axes = plt.subplots(2, n_strat, figsize=(6 * n_strat, 9), squeeze=False)
    for col, strat in enumerate(strategies):
        color = colors.get(strat, 'grey')
        sub   = patient_df[patient_df['strategy'] == strat]
        for row, (metric, ylabel) in enumerate([
            ('val_auc',       'Val AUC'),
            ('val_score_gap', 'Val score gap (μ_pos−μ_neg)'),
        ]):
            ax = axes[row, col]
            for _, grp in sub.groupby('subject'):
                ax.plot(grp['outer_epoch'], grp[metric],
                        alpha=0.15, linewidth=0.6, color=color)
            mean_c = sub.groupby('outer_epoch')[metric].mean()
            ax.plot(mean_c.index, mean_c.values, color='black', linewidth=2.2, label='Mean')
            if metric == 'val_score_gap':
                ax.axhline(0, color='red', linestyle='--', linewidth=1.0, alpha=0.6)
            if row == 0:
                ax.set_title(strat, fontsize=12, fontweight='bold')
            ax.set_xlabel('Outer epoch')
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
    fig.suptitle('Per-patient query metrics · mean (black)', fontsize=13)
    fig.tight_layout()
    p = f'{out_dir}/patient_curves.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    upload_to_gcs(p, save_gcs.rstrip('/') + '/patient_curves.png')

    # Final-epoch distributions
    final = (patient_df.sort_values('outer_epoch')
             .groupby(['subject', 'strategy']).last().reset_index())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (metric, ylabel, hline) in zip(axes, [
        ('val_auc',       'Val AUC',                    None),
        ('val_score_gap', 'Val score gap (μ_pos−μ_neg)', 0.0),
        ('query_loss',    'Query loss',                  None),
    ]):
        data = [final.loc[final['strategy'] == s, metric].dropna().values for s in strategies]
        bp   = ax.boxplot(data, labels=strategies, patch_artist=True, showfliers=False, widths=0.5)
        for patch, strat in zip(bp['boxes'], strategies):
            patch.set_facecolor(colors.get(strat, 'grey'))
            patch.set_alpha(0.55)
        for xi, (strat, vals) in enumerate(zip(strategies, data), start=1):
            ax.scatter(np.full(len(vals), xi) + np.random.uniform(-0.18, 0.18, len(vals)),
                       vals, s=8, alpha=0.4, color=colors.get(strat, 'grey'), zorder=3)
            if len(vals):
                ax.scatter([xi], [np.nanmean(vals)], marker='D', s=60, color='black', zorder=5)
        if hline is not None:
            ax.axhline(hline, color='red', linestyle='--', linewidth=1.0, alpha=0.6)
        ax.set_title(ylabel, fontsize=11, fontweight='bold')
        ax.set_xlabel('Strategy')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, axis='y')
    fig.suptitle('Final-epoch distributions (box + jitter; diamond = mean)', fontsize=13)
    fig.tight_layout()
    p = f'{out_dir}/final_distributions.png'
    fig.savefig(p, dpi=150, bbox_inches='tight')
    plt.close(fig)
    upload_to_gcs(p, save_gcs.rstrip('/') + '/final_distributions.png')

    print(f'All plots saved to {save_gcs}')


# ── Argument parser ────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='FOMAML / ANIL meta-training for SpikeNet2Temporal')

    p.add_argument('--data-dir-aeeg',    required=True)
    p.add_argument('--csv-aeeg-full',    required=True)
    p.add_argument('--split-csv-aeeg',   required=True)
    p.add_argument('--pretrained-ckpt',  required=True)
    p.add_argument('--save-dir',         required=True)
    p.add_argument('--data-archive-aeeg', default=None)

    p.add_argument('--lbl-spike',    required=True, type=lambda s: s.split(','))
    p.add_argument('--lbl-baseline', required=True, type=lambda s: s.split(','))

    p.add_argument('--unfreeze-strategies', default='anil,anil_last1,last2',
                   type=lambda s: [x.strip() for x in s.split(',')])
    p.add_argument('--target-tier', type=int, default=None, choices=[1, 2, 3])

    p.add_argument('--meta-epochs',        type=int,   default=50)
    p.add_argument('--patients-per-step',  type=int,   default=32)
    p.add_argument('--n-inner-steps',      type=int,   default=5)
    p.add_argument('--inner-lr',           type=float, default=1e-2)
    p.add_argument('--outer-lr',           type=float, default=1e-4)
    p.add_argument('--inner-batch-size',   type=int,   default=16)
    p.add_argument('--backbone-lr-factor', type=float, default=0.1,
                   help='Backbone LR = outer_lr × this factor (default 0.1). '
                        'Lower → less backbone drift → better generalisation.')
    p.add_argument('--weight-decay',       type=float, default=0.0,
                   help='L2 regularisation on outer Adam optimizer (default 0, try 1e-3).')
    p.add_argument('--cosine-schedule',    action='store_true', default=False)

    p.add_argument('--focal-loss',         action='store_true', default=False)
    p.add_argument('--focal-loss-alpha',   type=float, default=0.25)

    # Meta-validation / early stopping
    p.add_argument('--meta-val-fraction', type=float, default=0.15,
                   help='Fraction of eligible patients held out as meta-val set '
                        '(default 0.15). Set to 0 to disable.')
    p.add_argument('--meta-val-patience', type=int, default=10,
                   help='Early-stop patience on meta-val AUC (default 10). '
                        'Set to 0 to disable early stopping.')

    p.add_argument('--random-seed',   type=int, default=42)
    p.add_argument('--num-workers',   type=int, default=4)
    p.add_argument('--cache-workers', type=int, default=64)

    args = p.parse_args()

    bad = set(args.unfreeze_strategies) - set(STRATEGY_MAP.keys())
    if bad:
        p.error(f'Invalid strategies: {bad}. Valid: {sorted(STRATEGY_MAP.keys())}')

    return args


# ── GPU distribution helper ────────────────────────────────────────────────────

def _assign_gpus(n_gpus, n_strats):
    if n_gpus == 0:
        return [[-1]] * n_strats
    if n_strats >= n_gpus:
        return [[i % n_gpus] for i in range(n_strats)]
    base  = n_gpus // n_strats
    extra = n_gpus % n_strats
    assignment, start = [], 0
    for i in range(n_strats):
        n = base + (1 if i < extra else 0)
        assignment.append(list(range(start, start + n)))
        start += n
    return assignment


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if sys.platform == 'darwin':
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    n_gpus   = torch.cuda.device_count() if torch.cuda.is_available() else 0

    print(f'CUDA GPUs: {n_gpus}  |  Strategies: {args.unfreeze_strategies}')
    print(f'  Each strategy runs sequentially using all GPUs: {list(range(n_gpus)) if n_gpus else ["cpu"]}')
    print(f'  backbone_lr_factor={args.backbone_lr_factor}  '
          f'weight_decay={args.weight_decay}  '
          f'meta_val_fraction={args.meta_val_fraction}  '
          f'meta_val_patience={args.meta_val_patience}')

    run_ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    args.save_dir = args.save_dir.rstrip('/') + '/' + run_ts
    print(f'Save directory: {args.save_dir}')

    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    local_ckpt = '/tmp/pretrained_fomaml.ckpt'
    if args.pretrained_ckpt.startswith('gs://'):
        download_from_gcs(args.pretrained_ckpt, local_ckpt)
    else:
        local_ckpt = args.pretrained_ckpt

    print('Loading AEEG window CSV...')
    local_csv = f'/tmp/{os.path.basename(args.csv_aeeg_full)}'
    download_from_gcs(args.csv_aeeg_full, local_csv)
    df = pd.read_csv(local_csv, low_memory=False)
    required_cols = {'row', 'npy_file_name', 'position_from_annotation', 'label'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns in window CSV: {missing}')
    df['spike'] = df['label'].isin(args.lbl_spike).astype(int)
    df = df[df['label'].isin(args.lbl_spike) | df['label'].isin(args.lbl_baseline)].reset_index(drop=True)

    empty_info_uri = args.csv_aeeg_full.replace('.csv', '_emptyFileInfo.csv')
    local_empty    = f'/tmp/{os.path.basename(empty_info_uri)}'
    try:
        download_from_gcs(empty_info_uri, local_empty)
        audit   = pd.read_csv(local_empty)
        ok_rows = set(audit.loc[~audit['is_empty'].astype(bool), 'row'])
        n_before = len(df)
        df = df[df['row'].isin(ok_rows)].reset_index(drop=True)
        print(f'Empty-file filter: removed {n_before - len(df):,} rows')
    except Exception as exc:
        print(f'[WARN] Could not load empty-file info ({exc}) — skipping filter')

    print('Loading split CSV...')
    local_split = '/tmp/aeeg_split_fomaml.csv'
    download_from_gcs(args.split_csv_aeeg, local_split)
    split_df = pd.read_csv(local_split)
    print(f'Split CSV: {len(split_df):,} rows, {split_df["subject"].nunique():,} subjects')

    if args.target_tier is not None and 'tier' in split_df.columns:
        split_df = split_df[split_df['tier'] == args.target_tier]
        print(f'Filtered to tier={args.target_tier}: {split_df["subject"].nunique():,} subjects')

    split_cols = split_df[['row_number', 'subject', 'split', 'total_days', 'day_number']].copy()
    if 'subject' in df.columns:
        df = df.drop(columns=['subject'])
    df = df.merge(split_cols, left_on='row', right_on='row_number', how='inner').drop(columns=['row_number'])

    FINETUNE_SPLITS = {'val', 'finetune_train', 'intrasubj_val'}
    df_eligible = df[df['split'].isin(FINETUNE_SPLITS)].copy()

    support_df_all = df_eligible[df_eligible['day_number'] == 1].reset_index(drop=True)
    query_df_all   = df_eligible[df_eligible['day_number'] >  1].reset_index(drop=True)

    eligible = sorted(
        set(support_df_all['subject'].unique()) & set(query_df_all['subject'].unique())
    )
    skipped = set(df_eligible['subject'].unique()) - set(eligible)
    print(f'\nEligible patients: {len(eligible)}')
    if skipped:
        print(f'Skipped (missing Day-1 or Day-2+): {len(skipped)}')

    patients = []
    for subject in eligible:
        sup_df = support_df_all[support_df_all['subject'] == subject].reset_index(drop=True)
        qry_df = query_df_all[query_df_all['subject'] == subject].reset_index(drop=True)
        sup_events = sup_df.groupby('row')['spike'].first()
        qry_events = qry_df.groupby('row')['spike'].first()
        if len(sup_events) == 0 or len(qry_events) == 0:
            continue
        patients.append({
            'subject':       subject,
            'support_df':    sup_df,
            'query_df':      qry_df,
            'n_support':     int(len(sup_events)),
            'n_query':       int(len(qry_events)),
            'n_support_pos': int(sup_events.sum()),
            'n_query_pos':   int(qry_events.sum()),
        })

    if not patients:
        raise RuntimeError('No eligible patients found.')

    # ── Meta-train / meta-val split ───────────────────────────────────────────
    random.shuffle(patients)
    n_meta_val     = int(len(patients) * args.meta_val_fraction) if args.meta_val_fraction > 0 else 0
    meta_val_pats  = patients[:n_meta_val]
    meta_train_pats = patients[n_meta_val:]
    print(f'Meta-train patients: {len(meta_train_pats)} | Meta-val patients: {n_meta_val}')

    if args.data_archive_aeeg:
        data_dir = cache_npy_files_from_archive(args.data_archive_aeeg, '/tmp/Data_nexus_aeeg')
    else:
        data_dir = cache_npy_files(args.data_dir_aeeg, '/tmp/Data_nexus_aeeg',
                                   n_workers=args.cache_workers)

    local_results = '/tmp/fomaml_results'
    os.makedirs(local_results, exist_ok=True)

    # Strategies always run sequentially so GPU worker processes are spawned
    # from the main process (no nesting). Each strategy gets all GPUs since
    # only one runs at a time — better per-strategy throughput than splitting.
    all_gpu_ids = list(range(n_gpus)) if n_gpus > 0 else [-1]
    jobs = []
    for strategy in args.unfreeze_strategies:
        jobs.append({
            'strategy':            strategy,
            'gpu_ids':             all_gpu_ids,
            'args':                args,
            'meta_train_patients': meta_train_pats,
            'meta_val_patients':   meta_val_pats,
            'data_dir':            data_dir,
            'local_ckpt':          local_ckpt,
            'local_results':       local_results,
            'save_dir':            args.save_dir,
        })

    all_epoch_rows    = []
    all_patient_rows  = []
    all_metaval_rows  = []

    if True:
        for job in jobs:
            try:
                result = _strategy_worker(job)
                all_epoch_rows.extend(result['epoch_rows'])
                all_patient_rows.extend(result['patient_rows'])
                all_metaval_rows.extend(result.get('metaval_pt_rows', []))
            except Exception as exc:
                print(f"[{job['strategy']}] FAILED: {exc}")

    if not all_epoch_rows:
        print('No strategies completed.')
        return

    epoch_df   = pd.DataFrame(all_epoch_rows)
    patient_df = pd.DataFrame(all_patient_rows)
    epoch_df.to_csv(  f'{local_results}/per_epoch_metrics.csv',   index=False)
    patient_df.to_csv(f'{local_results}/per_patient_metrics.csv', index=False)
    upload_to_gcs(f'{local_results}/per_epoch_metrics.csv',
                  args.save_dir.rstrip('/') + '/per_epoch_metrics.csv')
    upload_to_gcs(f'{local_results}/per_patient_metrics.csv',
                  args.save_dir.rstrip('/') + '/per_patient_metrics.csv')

    if all_metaval_rows:
        metaval_df = pd.DataFrame(all_metaval_rows)
        metaval_df.to_csv(f'{local_results}/per_patient_metaval_metrics.csv', index=False)
        upload_to_gcs(f'{local_results}/per_patient_metaval_metrics.csv',
                      args.save_dir.rstrip('/') + '/per_patient_metaval_metrics.csv')

    _make_plots(epoch_df, patient_df, local_results, args.save_dir)

    final = (patient_df.sort_values('outer_epoch')
             .groupby(['subject', 'strategy']).last().reset_index())
    print('\n=== FOMAML SUMMARY (final epoch, mean across patients) ===')
    agg = final.groupby('strategy')[['val_auc', 'val_score_gap', 'query_loss']].agg(
        ['mean', 'median', 'std']
    )
    print(agg.to_string())


if __name__ == '__main__':
    main()
