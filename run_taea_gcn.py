"""Standalone cross-platform CLI for TAEA-GCN verification, DEAP preparation, and training.

Copyright (c) 2026 dxw2544523082 (https://github.com/dxw2544523082/TAEA-GCN)
Academic research and reproducibility only. See NOTICE and LICENSE.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from experiments.performance.electrode_time.model import GROUPS
from experiments.performance.m11_dev.arms import ARMS
from experiments.performance.m11_dev.model import build as build_m11_dev
from experiments.performance.p5.model import ORDER as P5_MODELS
from experiments.performance.p5.model import build as build_p5
from experiments.pilot_preprocessing import apply_channelwise_zscore, fit_channelwise_zscore
from experiments.v26.prepare import ORDER as FRO_ORDER
from utils.utils import LabelSmoothing


ALL_MODELS = tuple(dict.fromkeys(list(P5_MODELS) + ["M1-EW"] + list(ARMS.keys())))


def default_protocol():
    return SimpleNamespace(
        input_shape=[1, 32, 512],
        target_rate=128,
        sampling_rate=128,
        pool=16,
        pool_step_rate=0.25,
        graph_type="fro",
        num_class=2,
        T=64,
        hidden=32,
        dropout=0.5,
    )


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_any_model(name: str):
    cfg = default_protocol()
    graph = list(GROUPS)
    if name in ARMS or name == "M1-EW":
        return build_m11_dev(name, cfg, graph)
    if name in P5_MODELS:
        return build_p5(name, cfg, graph)
    raise ValueError(f"Unsupported model {name!r}. Choose from: {', '.join(ALL_MODELS)}")


def compute_dgcnn_de(x_np: np.ndarray, fs: int = 128) -> np.ndarray:
    """Compute 5-band differential entropy features [N, 1, 32, 5] for DGCNN."""
    from scipy.signal import butter, sosfiltfilt

    bands = ((1, 4), (4, 8), (8, 14), (14, 31), (31, 50))
    feats = []
    for band in bands:
        sos = butter(5, band, btype="bandpass", fs=fs, output="sos")
        z = sosfiltfilt(sos, x_np, axis=-1)
        de = 0.5 * np.log(2.0 * np.pi * np.e * np.maximum(z.var(axis=-1), 1e-12))
        feats.append(de)
    return np.stack(feats, axis=-1).astype(np.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = np.bincount(2 * y_true + y_pred, minlength=4).reshape(2, 2)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    total = max(tn + fp + fn + tp, 1)
    acc = (tp + tn) / total
    low_rec = tn / max(tn + fp, 1)
    high_rec = tp / max(tp + fn, 1)
    ba = 0.5 * (low_rec + high_rec)
    bin_f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    neg_f1 = (2 * tn) / max(2 * tn + fp + fn, 1)
    macro_f1 = 0.5 * (bin_f1 + neg_f1)
    return {
        "acc": round(acc * 100.0, 4),
        "binary_f1": round(bin_f1 * 100.0, 4),
        "macro_f1": round(macro_f1 * 100.0, 4),
        "balanced_acc": round(ba * 100.0, 4),
        "high_recall": round(high_rec * 100.0, 4),
        "low_recall": round(low_rec * 100.0, 4),
        "confusion": cm.tolist(),
    }


def run_verify(check_all_12: bool = False):
    import models.models as mm
    import models.networks as nw

    mm.DEVICE = "cpu"
    nw.DEVICE = "cpu"
    torch.manual_seed(3407)
    x = torch.randn(2, 1, 32, 512)

    m11 = build_any_model("M11").eval()
    n_params = sum(p.numel() for p in m11.parameters())
    with torch.no_grad():
        out = m11(x)
    assert n_params == 929301, f"Unexpected M11 params: {n_params}"
    assert tuple(out.shape) == (2, 2) and torch.isfinite(out).all()

    # Single-electrode impulse isolation check (Eq. 18)
    x_imp = x.clone()
    x_imp[:, :, 7, :] += 5.0
    with torch.no_grad():
        f_base = m11.electrode_features(x)
        f_imp = m11.electrode_features(x_imp)
    diff = (f_imp - f_base).abs()
    other = torch.ones(32, dtype=torch.bool)
    other[7] = False
    other_max = float(diff[:, other, :].max())
    self_max = float(diff[:, 7, :].max())
    assert other_max == 0.0 and self_max > 0.0
    print(f"[OK] TAEA-GCN (M11): params={n_params:,}, shape={tuple(out.shape)}, "
          f"cross_electrode_max_diff={other_max:.1f}, target_electrode_diff={self_max:.4f}")

    # Verify all 6 ablation arms
    for arm in ARMS:
        net = build_any_model(arm).eval()
        with torch.no_grad():
            y = net(x)
        assert tuple(y.shape) == (2, 2) and torch.isfinite(y).all()
        print(f"  [OK] Ablation arm {arm:20s} | params={sum(p.numel() for p in net.parameters()):,}")

    if check_all_12:
        x_de = torch.randn(2, 1, 32, 5)
        for name in P5_MODELS:
            net = build_any_model(name).eval()
            inp = x_de if name == "DGCNN" else x
            with torch.no_grad():
                y = net(inp)
            assert tuple(y.shape) == (2, 2) and torch.isfinite(y).all()
            print(f"  [OK] Model {name:16s} | params={sum(p.numel() for p in net.parameters()):,}")


def run_prepare_deap(raw_dir: Path, out_dir: Path, label_dim: int = 1):
    """Prepare DEAP 60 s stimulus segments (15 x 4 s at 128 Hz) in Fro channel order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in range(32):
        src = raw_dir / f"s{sid + 1:02d}.dat"
        if not src.is_file():
            raise FileNotFoundError(f"Missing DEAP raw file: {src}")
        with src.open("rb") as f:
            raw = pickle.load(f, encoding="latin1")
        eeg = raw["data"][:, FRO_ORDER, :]  # (40, 32, 8064)
        score = raw["labels"][:, label_dim]  # default 1 = arousal
        labels = np.repeat((score > 5.0).astype(np.int64)[:, None], 15, axis=1)
        stim = eeg[:, :, 384:8064].reshape(40, 32, 15, 512).transpose(0, 2, 1, 3)[:, :, None]
        stim = stim.astype(np.float32)
        dst = out_dir / f"sub{sid}.hdf"
        with h5py.File(dst, "w") as h:
            h["data"] = stim
            h["label"] = labels
            h.attrs.update(fs=128, source_start=384, source_stop=8064, graph_type="fro")
        print(f"[Prepared] {dst.name}: data={stim.shape}, high_trials={int(labels[:, 0].sum())}/40")


def run_train(args):
    import models.models as mm
    import models.networks as nw

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    mm.DEVICE = str(device)
    nw.DEVICE = str(device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for sid in args.subjects:
        path = data_dir / f"sub{sid}.hdf"
        if not path.is_file():
            raise FileNotFoundError(f"Subject HDF5 not found: {path}")
        with h5py.File(path, "r") as h:
            x_all = np.asarray(h["data"], dtype=np.float32)  # (40, 15, 1, 32, 512)
            y_all = np.asarray(h["label"], dtype=np.int64)   # (40, 15)
        trial_labels = y_all[:, 0]

        for seed in args.seeds:
            skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)
            for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(trial_labels)), trial_labels)):
                run_seed = 100 * seed + fold
                seed_everything(run_seed)

                x_tr_raw = x_all[tr_idx].reshape(-1, 1, 32, 512)
                y_tr = y_all[tr_idx].reshape(-1)
                x_va_raw = x_all[va_idx].reshape(-1, 1, 32, 512)
                y_va = y_all[va_idx].reshape(-1)

                # Fit channel-wise Z-score strictly on training trials
                stats = fit_channelwise_zscore(x_tr_raw)
                x_tr = apply_channelwise_zscore(x_tr_raw, stats)
                x_va = apply_channelwise_zscore(x_va_raw, stats)

                if args.model == "DGCNN":
                    x_tr = compute_dgcnn_de(x_tr)
                    x_va = compute_dgcnn_de(x_va)

                tr_loader = DataLoader(
                    TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
                    batch_size=args.batch_size,
                    shuffle=True,
                )
                va_loader = DataLoader(
                    TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va)),
                    batch_size=args.batch_size,
                    shuffle=False,
                )

                model = build_any_model(args.model).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
                criterion = LabelSmoothing(args.label_smoothing) if args.label_smoothing > 0 else torch.nn.CrossEntropyLoss()

                failed = False
                for _epoch in range(1, args.epochs + 1):
                    model.train()
                    for bx, by in tr_loader:
                        bx, by = bx.to(device), by.to(device)
                        optimizer.zero_grad()
                        logits = model(bx)
                        loss = criterion(logits, by)
                        if not torch.isfinite(loss):
                            failed = True
                            break
                        loss.backward()
                        optimizer.step()
                        if hasattr(model, "constrain"):
                            model.constrain()
                    if failed:
                        break

                if failed:
                    rec = dict(subject=sid, model=args.model, seed=seed, fold=fold, status="failed_nan")
                    print(f"[FAIL-NaN] sub{sid:02d} {args.model} seed={seed} fold={fold}")
                else:
                    model.eval()
                    preds = []
                    with torch.no_grad():
                        for bx, _ in va_loader:
                            logits = model(bx.to(device))
                            preds.append(logits.argmax(dim=1).cpu().numpy())
                    y_pred = np.concatenate(preds, axis=0)
                    metrics = compute_metrics(y_va, y_pred)
                    rec = dict(subject=sid, model=args.model, seed=seed, fold=fold, status="ok", **metrics)
                    print(
                        f"[OK] sub{sid:02d} {args.model} seed={seed} fold={fold} | "
                        f"ACC={metrics['acc']:.2f}% BinF1={metrics['binary_f1']:.2f}% "
                        f"BA={metrics['balanced_acc']:.2f}%"
                    )
                records.append(rec)

    if out_dir is not None:
        out_path = out_dir / f"{args.model}_summary.json"
        out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved run summary to: {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="TAEA-GCN verification, DEAP preparation, and training CLI")
    p.add_argument("--mode", choices=["verify", "prepare-deap", "train"], default="verify")
    p.add_argument("--check-all-12", action="store_true", help="Also verify all 12 comparison models in verify mode")
    p.add_argument("--raw-dir", type=str, default="", help="Path to DEAP data_preprocessed_python")
    p.add_argument("--data-dir", type=str, default="data_eeg_DEAP_A_v26_stim")
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--label-dim", type=int, default=1, help="DEAP label column (0=valence, 1=arousal)")
    p.add_argument("--model", type=str, default="M11", choices=ALL_MODELS)
    p.add_argument("--subjects", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--seeds", type=int, nargs="+", default=[3407])
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode == "verify":
        run_verify(check_all_12=args.check_all_12)
    elif args.mode == "prepare-deap":
        if not args.raw_dir or not args.out_dir:
            raise ValueError("--raw-dir and --out-dir are required for prepare-deap mode")
        run_prepare_deap(Path(args.raw_dir), Path(args.out_dir), label_dim=args.label_dim)
    elif args.mode == "train":
        run_train(args)


if __name__ == "__main__":
    main()
