"""Evaluate the trained ablation models on the held-out test videos.

    python -m src.training.evaluate_ablation --smoke-test
    python -m src.training.evaluate_ablation --models cnn_only cnn_bigru

For every model with a checkpoint (``checkpoints/classifier_<model>_best.pth``):
test-set accuracy, precision, recall, F1, balanced accuracy, ROC-AUC, PR-AUC,
95% bootstrap confidence intervals (resampling videos), confusion matrix,
parameter counts and inference latency per video.

Outputs
* ``reports/metrics/ablation_summary.{csv,md}`` and ``ablation_results.json``
* ``reports/metrics/test_predictions_<model>.csv`` (per-video P(fake))
* ``reports/figures/training_curves.png`` (+ ``training_curves_<model>.png``):
  train vs val loss and accuracy per epoch
* ``reports/figures/confusion_matrices.png``: counts and row-normalised
* ``reports/figures/roc_curves.png``: all models on one ROC plot with AUC
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import FaceSequenceDataset
from src.data.transforms import build_transforms
from src.models.architectures import MODEL_LABELS, MODEL_NAMES, build_model, count_parameters
from src.training.metrics import binary_metrics, bootstrap_ci
from src.utils.config import ProjectPaths, get_paths, load_config
from src.utils.io import get_logger, read_json, write_json
from src.utils.seed import get_device, set_seed

log = get_logger(__name__)

# Reference categorical palette slots 1-3 (one fixed hue per model), text and grid tokens
MODEL_COLORS = {"cnn_only": "#257de0", "cnn_bilstm": "#f47230", "cnn_bigru": "#00b894"}
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
TEXT_PRIMARY, TEXT_SECONDARY, GRID, BASELINE = "#191919", "#666666", "#e6e6e6", "#9e9e9e"
CLASS_LABELS = ["Real", "Fake"]


def _style(plt) -> None:
    plt.rcParams.update({"font.size": 9, "text.color": TEXT_PRIMARY, "axes.labelcolor": TEXT_SECONDARY,
                         "axes.titlecolor": TEXT_PRIMARY, "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
                         "axes.edgecolor": "#bdbdbd", "savefig.facecolor": "white"})


def _clean_axes(ax) -> None:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_model(ckpt_path: Path, cfg: Mapping, paths: ProjectPaths, device: str, n_boot: int) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta = ckpt["meta"]
    model = build_model(meta["model_name"], {"models": meta["models"]}, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    ds = FaceSequenceDataset(paths.faces, "test", build_transforms(cfg, train=False), "sequence", meta["num_frames"])
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    labels, probs, ids, times = [], [], [], []
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    for i, batch in enumerate(loader):
        x = batch["x"].to(device)
        sync()
        t0 = time.perf_counter()
        logit = model(x)["logit"]
        sync()
        if i > 0 or len(loader) == 1:  # first call includes one-off allocation / kernel selection
            times.append(time.perf_counter() - t0)
        labels += batch["y"].tolist()
        probs += torch.sigmoid(logit.float()).cpu().tolist()
        ids += list(batch["video_id"])

    thr = float(meta.get("threshold", 0.5))
    return {
        "model": meta["model_name"],
        "checkpoint": ckpt_path.as_posix(),
        "best_epoch": meta["epoch"],
        "monitor": meta["monitor"],
        "best_val_score": meta["best_score"],
        "num_frames": meta["num_frames"],
        "backbone": meta["models"]["cnn"]["backbone"],
        "params": count_parameters(model),
        "inference_ms_per_video": round(1000 * float(np.mean(times)), 1) if times else None,
        "test": binary_metrics(labels, probs, thr),
        "ci95": bootstrap_ci(labels, probs, ("accuracy", "f1", "roc_auc"), n_boot=n_boot, threshold=thr),
        "predictions": {"video_id": ids, "label": labels, "prob_fake": probs},
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_training_curves(histories: dict[str, dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    names = list(histories)
    fig, axes = plt.subplots(len(names), 2, figsize=(9, 2.9 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        h = histories[name]["history"]
        ep = [r["epoch"] for r in h]
        best = histories[name].get("best_epoch")
        for col, (metric, title) in enumerate((("loss", "BCE loss"), ("accuracy", "Accuracy"))):
            ax = axes[row, col]
            for split, color in (("train", TRAIN_COLOR), ("val", VAL_COLOR)):
                vals = [r[f"{split}_{metric}"] for r in h]
                ax.plot(ep, vals, color=color, linewidth=2, marker="o", markersize=4, label=split.capitalize(),
                        solid_capstyle="round")
            if best and best > 0:
                ax.axvline(best, color=BASELINE, linewidth=1, zorder=0)
                ax.annotate("best epoch", (best, 0), xycoords=("data", "axes fraction"), xytext=(3, 3),
                            textcoords="offset points", fontsize=7, color=TEXT_SECONDARY, va="bottom")
            if metric == "accuracy":
                ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{MODEL_LABELS[name]} - {title}", loc="left", fontsize=10)
            ax.set_xlabel("Epoch")
            ax.set_xticks(ep if len(ep) <= 12 else ep[:: max(1, len(ep) // 10)])
            _clean_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False)
    fig.suptitle("Training vs validation", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96 if len(names) > 1 else 0.9))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(results: dict[str, dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    names = list(results)
    fig, axes = plt.subplots(len(names), 2, figsize=(7, 3.1 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        m = results[name]["test"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
        for col, (mat, title, fmt) in enumerate(((cm, "counts", "{:.0f}"), (norm, "row-normalised", "{:.2f}"))):
            ax = axes[row, col]
            vmax = mat.max() if mat.max() > 0 else 1
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax)
            for i in range(2):
                for j in range(2):
                    dark_cell = mat[i, j] / vmax > 0.55
                    ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=11,
                            color="white" if dark_cell else TEXT_PRIMARY)
            ax.set_xticks([0, 1], CLASS_LABELS)
            ax.set_yticks([0, 1], CLASS_LABELS)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"{MODEL_LABELS[name]} ({title})", loc="left", fontsize=10)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0)
    fig.suptitle(f"Test confusion matrices (threshold {results[names[0]]['test']['threshold']})", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97 if len(names) > 1 else 0.9))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_roc_curves(results: dict[str, dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    _style(plt)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0, 1], [0, 1], color=BASELINE, linewidth=1, linestyle=(0, (4, 3)), label="Chance (AUC = 0.50)")
    for name, r in results.items():
        y, p = np.array(r["predictions"]["label"]), np.array(r["predictions"]["prob_fake"])
        if len(np.unique(y)) < 2:
            log.warning("ROC undefined for %s (one class in test set)", name)
            continue
        fpr, tpr, _ = roc_curve(y, p)
        auc = r["test"]["roc_auc"]
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2, solid_joinstyle="round",
                label=f"{MODEL_LABELS[name]} (AUC = {auc:.3f})")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate (real flagged as fake)")
    ax.set_ylabel("True positive rate (fakes caught)")
    n = next(iter(results.values()))["test"]["n"]
    ax.set_title(f"ROC - test set ({n} videos)", loc="left", fontsize=11)
    ax.legend(loc="lower right", frameon=False)
    _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def summary_table(results: dict[str, dict], histories: dict[str, dict]) -> pd.DataFrame:
    def ci(r, k):
        c = r["ci95"].get(k, {})
        return f"[{c['low']:.3f}, {c['high']:.3f}]" if c.get("low") is not None else "n/a"

    rows = []
    for name, r in results.items():
        m, h = r["test"], histories.get(name, {})
        rows.append({
            "Model": MODEL_LABELS[name],
            "Backbone": r["backbone"],
            "Params (M)": round(r["params"]["total"] / 1e6, 2),
            "Accuracy": m["accuracy"], "Accuracy 95% CI": ci(r, "accuracy"),
            "Precision": m["precision"], "Recall": m["recall"],
            "F1": m["f1"], "F1 95% CI": ci(r, "f1"),
            "ROC-AUC": m["roc_auc"], "ROC-AUC 95% CI": ci(r, "roc_auc"),
            "PR-AUC": m["pr_auc"], "Balanced acc.": m["balanced_accuracy"],
            "TN/FP/FN/TP": f"{m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}",
            f"Best val ({r['monitor']})": r["best_val_score"], "Best epoch": r["best_epoch"],
            "Epochs run": h.get("epochs_completed"),
            "Inference (ms/video)": r["inference_ms_per_video"],
        })
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, results: dict[str, dict], smoke: bool, device: str) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "n/a"
        return f"{v:.4f}" if isinstance(v, float) and abs(v) <= 1 else (f"{v:.2f}" if isinstance(v, float) else str(v))

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    r0 = next(iter(results.values()))
    n_real = r0["test"]["tn"] + r0["test"]["fp"]
    notes = [
        "",
        f"Held-out test split: {r0['test']['n']} videos ({n_real} real, {r0['test']['n'] - n_real} fake), "
        f"{r0['num_frames']} frames each. Positive class = fake; decision threshold {r0['test']['threshold']}.",
        "95% CIs: percentile bootstrap over test videos. Inference: one video (T frames) per forward pass, "
        f"batch 1, on `{device}`.",
        "All models share the backbone, head, training recipe and data; only the temporal module differs.",
    ]
    if smoke:
        notes.append("**Smoke test**: 2 epochs from random initialisation on synthetic data - verifies the pipeline only.")
    return "\n".join(lines + notes) + "\n"


def run_ablation(cfg: Mapping, paths: ProjectPaths, smoke_test: bool, models: list[str] | None = None,
                 device: str | None = None) -> pd.DataFrame:
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=False)
    ckpt_dir, metrics_dir, fig_dir = paths.outputs(smoke_test)
    device = device or ("cpu" if smoke_test else get_device(cfg["project"]["device"]))
    names = models or list(cfg.get("evaluation", {}).get("models", MODEL_NAMES))
    n_boot = int(cfg.get("evaluation", {}).get("bootstrap_samples", 1000))

    results, histories = {}, {}
    for name in names:
        ckpt = ckpt_dir / f"classifier_{name}_best.pth"
        if not ckpt.exists():
            log.warning("No checkpoint for %s (%s) - skipping", name, ckpt)
            continue
        log.info("Evaluating %s on the test split", name)
        results[name] = evaluate_model(ckpt, cfg, paths, device, n_boot)
        hist = metrics_dir / f"classifier_{name}_history.json"
        if hist.exists():
            histories[name] = read_json(hist)
        p = results[name]["predictions"]
        with (metrics_dir / f"test_predictions_{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["video_id", "label", "prob_fake"])
            w.writerows(zip(p["video_id"], p["label"], [round(v, 6) for v in p["prob_fake"]]))
    if not results:
        raise FileNotFoundError(f"No classifier checkpoints in {ckpt_dir} - run src.training.train_classifier first")

    df = summary_table(results, histories)
    df.to_csv(metrics_dir / "ablation_summary.csv", index=False)
    (metrics_dir / "ablation_summary.md").write_text(to_markdown(df, results, smoke_test, device), encoding="utf-8")
    write_json(metrics_dir / "ablation_results.json", {"smoke_test": smoke_test, "device": device, "results": results})

    if histories:
        plot_training_curves(histories, fig_dir / "training_curves.png")
        for name in histories:
            plot_training_curves({name: histories[name]}, fig_dir / f"training_curves_{name}.png")
    plot_confusion_matrices(results, fig_dir / "confusion_matrices.png")
    plot_roc_curves(results, fig_dir / "roc_curves.png")
    log.info("Ablation summary -> %s ; figures -> %s", metrics_dir / "ablation_summary.md", fig_dir)
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, smoke_test=args.smoke_test)
    df = run_ablation(cfg, get_paths(cfg), args.smoke_test, args.models, args.device)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
