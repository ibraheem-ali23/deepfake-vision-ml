"""Train one video-level deepfake classifier for the temporal ablation.

    python -m src.training.train_classifier --model cnn_bilstm --smoke-test
    python -m src.training.train_classifier --model cnn_only
    python -m src.training.train_classifier --model cnn_bigru --epochs 30

Training recipe (identical for all three models):

* AdamW with decoupled weight decay (none on biases / norms) and a lower
  learning rate for the fine-tuned backbone stages (``backbone_lr_mult``);
* CosineAnnealingLR over the epochs, gradient clipping;
* backbone frozen for ``freeze_backbone_epochs`` (head warm-up), then the last
  ``trainable_blocks`` stages are unfrozen (partial fine-tuning);
* BCEWithLogitsLoss with ``pos_weight = #real / #fake`` from the train split;
* early stopping + best checkpoint on ``training.monitor`` (val ROC-AUC by default);
* mixed precision (fp16 autocast + GradScaler) when CUDA is available.

Outputs: ``checkpoints/classifier_<model>_best.pth`` and
``reports/metrics/classifier_<model>_history.{json,csv}`` (per-epoch train/val
loss, accuracy, F1, ROC-AUC). ``--smoke-test`` writes to the ``smoke``
sub-folders, runs on CPU from random weights and needs no downloads.
"""

from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn

from src.data.dataset import build_dataloaders
from src.models.architectures import (
    MODEL_NAMES,
    build_model,
    count_parameters,
    effective_trainable_blocks,
    parameter_groups,
)
from src.training.metrics import EarlyStopping, binary_metrics
from src.utils.config import ProjectPaths, get_paths, load_config
from src.utils.io import get_logger, write_json
from src.utils.seed import get_device, set_seed

log = get_logger(__name__)


def effective_config(cfg: Mapping, smoke_test: bool) -> dict:
    """Copy of ``cfg`` with ``training.smoke`` overrides applied for smoke tests."""
    cfg = copy.deepcopy(dict(cfg))
    if smoke_test:
        s = cfg["training"].get("smoke", {})
        for k in ("epochs", "batch_size", "early_stopping_patience", "num_frames"):
            if k in s:
                cfg["training"][k] = s[k]
        cfg["models"]["cnn"]["pretrained"] = s.get("pretrained", False)
        if "freeze_backbone_epochs" in s:
            cfg["models"]["cnn"]["freeze_backbone_epochs"] = s["freeze_backbone_epochs"]
        cfg["training"]["device"] = s.get("device", "cpu")
    return cfg


def run_epoch(model: nn.Module, loader, criterion, device: str, threshold: float, optimizer=None, scaler=None,
              use_amp: bool = False, grad_clip: float | None = None) -> dict:
    """One pass over ``loader``; trains when ``optimizer`` is given. Returns loss + metrics."""
    train = optimizer is not None
    model.train(train)
    total_loss, n = 0.0, 0
    labels, probs, ids = [], [], []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].float().to(device)
        with torch.set_grad_enabled(train), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logit = model(x)["logit"]
            loss = criterion(logit.float(), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss: {loss.item()}")
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.detach()) * len(y)
        n += len(y)
        labels += batch["y"].tolist()
        probs += torch.sigmoid(logit.detach().float()).cpu().tolist()
        ids += list(batch["video_id"])
    m = binary_metrics(labels, probs, threshold)
    return {"loss": total_loss / max(n, 1), **m, "probs": probs, "labels": labels, "video_ids": ids}


def train_classifier(cfg: Mapping, paths: ProjectPaths, model_name: str, smoke_test: bool = False,
                     device: str | None = None) -> dict:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"--model must be one of {MODEL_NAMES}")
    cfg = effective_config(cfg, smoke_test)
    t, mc = cfg["training"], cfg["models"]["cnn"]
    device = device or t.get("device") or get_device(cfg["project"]["device"])
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    ckpt_dir, metrics_dir, _ = paths.outputs(smoke_test)

    loaders = build_dataloaders(cfg, paths, mode="sequence", num_frames=int(t["num_frames"]), batch_size=int(t["batch_size"]))
    train_labels = np.asarray(loaders["train"].dataset.labels)
    n_pos, n_neg = int((train_labels == 1).sum()), int((train_labels == 0).sum())
    pos_weight = torch.tensor([n_neg / n_pos if n_pos else 1.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = build_model(model_name, cfg).to(device)
    trainable_blocks = effective_trainable_blocks(mc)
    freeze_epochs = int(mc.get("freeze_backbone_epochs", 0))
    if not mc.get("pretrained", True):
        if freeze_epochs or int(mc.get("trainable_blocks", -1)) >= 0:
            log.warning("pretrained=False: training the full backbone (partial fine-tuning and the frozen "
                        "warm-up need pretrained BatchNorm statistics)")
        freeze_epochs = 0
    if freeze_epochs > 0:
        model.encoder.set_trainable_blocks(0)
    optimizer = torch.optim.AdamW(parameter_groups(model, float(t["lr"]), float(t.get("backbone_lr_mult", 1.0)), float(t["weight_decay"])))
    epochs = int(t["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=float(t.get("min_lr", 0.0)))
    use_amp = bool(t.get("mixed_precision", True)) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    monitor = t.get("monitor", "val_auc")
    early = EarlyStopping(int(t["early_stopping_patience"]), mode="min" if monitor == "val_loss" else "max")
    threshold = float(t.get("threshold", 0.5))
    key = {"val_auc": "roc_auc", "val_loss": "loss", "val_f1": "f1"}[monitor]

    ckpt = ckpt_dir / f"classifier_{model_name}_best.pth"
    hist_json = metrics_dir / f"classifier_{model_name}_history.json"
    hist_csv = metrics_dir / f"classifier_{model_name}_history.csv"
    params = count_parameters(model)
    log.info("Model %s | backbone=%s pretrained=%s | params total=%.2fM | train videos=%d (real=%d fake=%d, pos_weight=%.3f) | "
             "device=%s amp=%s", model_name, mc["backbone"], mc["pretrained"], params["total"] / 1e6, len(train_labels),
             n_neg, n_pos, pos_weight.item(), device, use_amp)

    history: list[dict] = []
    summary: dict = {}
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            model.encoder.set_trainable_blocks(trainable_blocks)
            log.info("Unfroze the last %s backbone stage(s)", "all" if trainable_blocks < 0 else trainable_blocks)
        t0 = time.perf_counter()
        tr = run_epoch(model, loaders["train"], criterion, device, threshold, optimizer, scaler, use_amp, t.get("grad_clip_norm"))
        with torch.inference_mode():
            va = run_epoch(model, loaders["val"], criterion, device, threshold)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        row = {"epoch": epoch, "lr": lr, "backbone_trainable_stages": model.encoder.n_trainable,
               "trainable_params": count_parameters(model)["trainable"], "epoch_time_s": round(time.perf_counter() - t0, 1)}
        for prefix, m in (("train", tr), ("val", va)):
            for k in ("loss", "accuracy", "f1", "roc_auc"):
                row[f"{prefix}_{k}"] = None if m[k] is None else round(float(m[k]), 5)
        history.append(row)
        improved = early.step(va[key], epoch)
        if improved:
            torch.save({"meta": {"model_name": model_name, "models": cfg["models"], "num_frames": int(t["num_frames"]),
                                 "image_size": int(cfg["preprocessing"]["image_size"]), "epoch": epoch, "monitor": monitor,
                                 "best_score": early.best, "threshold": threshold, "smoke_test": smoke_test},
                        "state_dict": model.state_dict()}, ckpt)
        log.info("[%s] epoch %d/%d  train loss=%.4f acc=%.3f f1=%.3f auc=%s | val loss=%.4f acc=%.3f f1=%.3f auc=%s%s (%.0fs)",
                 model_name, epoch, epochs, row["train_loss"], row["train_accuracy"], row["train_f1"], row["train_roc_auc"],
                 row["val_loss"], row["val_accuracy"], row["val_f1"], row["val_roc_auc"], "  *best*" if improved else "",
                 row["epoch_time_s"])

        summary = {
            "model": model_name, "smoke_test": smoke_test, "device": device, "backbone": mc["backbone"],
            "pretrained": bool(mc["pretrained"]), "params": params, "pos_weight": round(pos_weight.item(), 4),
            "monitor": monitor, "best_epoch": early.best_epoch,
            "best_score": None if early.best in (None, float("inf"), float("-inf")) else round(float(early.best), 5),
            "epochs_completed": epoch, "train_time_s": round(time.perf_counter() - t_start, 1),
            "checkpoint": ckpt.as_posix(), "history": history,
        }
        write_json(hist_json, summary)  # rewritten every epoch -> crash-safe logs
        with hist_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        if early.should_stop:
            log.info("Early stopping after %d epochs without %s improvement", early.patience, monitor)
            break

    log.info("Best %s=%s at epoch %d -> %s", monitor, summary["best_score"], early.best_epoch, ckpt)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true", help="CPU, 2 epochs, random init, synthetic data")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, smoke_test=args.smoke_test)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
        cfg["training"].setdefault("smoke", {})["epochs"] = args.epochs
    train_classifier(cfg, get_paths(cfg), args.model, smoke_test=args.smoke_test, device=args.device)


if __name__ == "__main__":
    main()
