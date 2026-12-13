"""Compare YOLOv8 and Faster R-CNN on the held-out split.

Reads ``yolo_metrics.json`` and ``faster_rcnn_metrics.json`` (written by the
two training scripts with the same evaluator) and produces

* ``reports/metrics/detector_comparison.csv`` and ``.md`` - comparison table,
* ``reports/figures/yolo_vs_faster_rcnn.png`` - grouped bars: detection quality
  (shared 0-1 axis), throughput (FPS) and model size (MB), one panel per unit,
* ``reports/figures/detector_samples.png`` (+ per-image JPEGs) - test images with
  ground truth and each model's boxes, class labels and confidences.

Usage::

    python -m src.detection.compare_detectors --smoke-test
    python -m src.detection.compare_detectors --vis-threshold 0.3
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import pandas as pd

from src.detection.evaluation import draw_detections, load_ground_truth
from src.detection.predictors import FasterRCNNPredictor, YoloPredictor, class_names, detection_cfg, prepare_ultralytics
from src.utils.config import ProjectPaths, get_paths, load_config
from src.utils.io import get_logger, imread, imwrite, read_json
from src.utils.seed import get_device

log = get_logger(__name__)

# Reference categorical palette, slots 1-2 (validated light-mode pair) + text/grid tokens
SERIES_COLORS = {"YOLOv8": "#257de0", "Faster R-CNN": "#f47230"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"

COLUMNS = [
    ("model", "Model"), ("arch", "Architecture"), ("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95"),
    ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("mean_iou", "Mean IoU"),
    ("fps", "FPS"), ("latency_ms", "Latency (ms)"), ("params_m", "Params (M)"), ("model_size_mb", "Size (MB, fp32)"),
    ("checkpoint_size_mb", "Checkpoint (MB)"), ("device", "Device"),
]


def build_table(reports: list[dict]) -> pd.DataFrame:
    rows = [{label: r.get(key) for key, label in COLUMNS} for r in reports]
    return pd.DataFrame(rows, columns=[label for _, label in COLUMNS])


def to_markdown(df: pd.DataFrame, reports: list[dict]) -> str:
    four_dp = {"mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "F1", "Mean IoU"}

    def fmt(col: str, v) -> str:
        if isinstance(v, float):
            return f"{v:.4f}" if col in four_dp else f"{v:.2f}"
        return "" if v is None else str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    lines += ["| " + " | ".join(fmt(c, v) for c, v in zip(df.columns, row)) + " |" for row in df.itertuples(index=False)]
    r0 = reports[0]
    notes = [
        "",
        f"Split: `{r0['eval_split']}` ({r0['num_images']} images). mAP from pycocotools; Precision/Recall/F1/Mean IoU "
        f"at confidence >= {r0['conf_threshold']} and IoU >= {r0['iou_threshold']} (class must match).",
        "FPS: end-to-end (pre-processing + inference + NMS), batch 1, after warm-up, on the listed device.",
        "Size (MB, fp32) = parameters x 4 bytes, comparable across checkpoint formats.",
    ]
    if any(r.get("smoke_test") for r in reports):
        notes.append("**Smoke test**: 1 epoch from random initialisation on synthetic data - numbers only verify the pipeline.")
    return "\n".join(lines + notes) + "\n"


def plot_comparison(reports: list[dict], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "text.color": TEXT_PRIMARY, "axes.labelcolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    panels = [
        ("Detection quality", [("map50", "mAP@0.5"), ("map50_95", "mAP@.5:.95"), ("precision", "Precision"), ("recall", "Recall")], (0, 1.08), "{:.2f}"),
        ("Throughput", [("fps", "FPS")], None, "{:.1f}"),
        ("Model size", [("model_size_mb", "MB (fp32)")], None, "{:.1f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3.2, 1, 1]})
    n = len(reports)
    width = min(0.32, 0.8 / n)
    for ax, (title, metrics, ylim, fmt) in zip(axes, panels):
        x = np.arange(len(metrics))
        for i, r in enumerate(reports):
            vals = [float(r.get(k) or 0.0) for k, _ in metrics]
            # 2px-ish surface gap between neighbouring bars via the white edge
            bars = ax.bar(x + (i - (n - 1) / 2) * width, vals, width, color=SERIES_COLORS.get(r["model"], "#888888"),
                          edgecolor="white", linewidth=1.5, label=r["model"], zorder=3)
            for b, v in zip(bars, vals):
                ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8, color=TEXT_PRIMARY)
        ax.set_xticks(x, [lbl for _, lbl in metrics])
        ax.set_xlim(-0.75, len(metrics) - 0.25)  # leave air so bars stay thin
        ax.set_title(title, fontsize=10, color=TEXT_PRIMARY, loc="left")
        if ylim:
            ax.set_ylim(*ylim)
        else:
            top = max(float(r.get(metrics[0][0]) or 0.0) for r in reports)
            ax.set_ylim(0, top * 1.18 if top > 0 else 1)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(reports), frameon=False, fontsize=9)
    r0 = reports[0]
    sub = f"{r0['eval_split']} split, {r0['num_images']} images, {r0['device']}"
    if any(r.get("smoke_test") for r in reports):
        sub += "  |  SMOKE TEST (1 epoch, random init)"
    fig.suptitle(f"YOLOv8 vs Faster R-CNN - {sub}", x=0.01, ha="left", fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor="white")
    plt.close(fig)


def pick_samples(coco: dict, n: int) -> list[dict]:
    """``n`` test images alternating between classes, spread over as many videos
    as possible: the middle frame of each video first, then further frames
    (quarter / three-quarter points, ...) when there are fewer videos than ``n``."""
    by_video: dict[str, list[dict]] = {}
    for im in coco["images"]:
        by_video.setdefault(im["video_id"], []).append(im)
    cat_of = {a["image_id"]: a["category_id"] for a in coco["annotations"]}
    pools: dict[int, list[dict]] = {}
    for rank_frac in (0.5, 0.25, 0.75, 0.0, 1.0):  # frame positions, best first
        for vid in sorted(by_video):
            ims = sorted(by_video[vid], key=lambda im: im["frame_index"])
            im = ims[min(len(ims) - 1, int(rank_frac * len(ims)))]
            pool = pools.setdefault(cat_of.get(im["id"], 0), [])
            if im not in pool:
                pool.append(im)
    picks, k = [], 0
    while len(picks) < n and any(pools.values()):
        cats = sorted(pools)
        pool = pools[cats[k % len(cats)]]
        if pool:
            picks.append(pool.pop(0))
        k += 1
    return picks


def save_sample_predictions(cfg: Mapping, paths: ProjectPaths, reports: dict[str, dict], fig_dir: Path,
                            device: str, vis_threshold: float, n: int) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split = reports["YOLOv8"]["eval_split"]
    coco_json = paths.detection_coco / "annotations" / f"instances_{split}.json"
    image_dir = paths.detection_coco / "images" / split
    coco, gt = load_ground_truth(coco_json)
    names = class_names(cfg)
    predictors = {
        "YOLOv8": YoloPredictor(Path(reports["YOLOv8"]["checkpoint"]), device=device, imgsz=reports["YOLOv8"]["train"]["imgsz"]),
        "Faster R-CNN": FasterRCNNPredictor(Path(reports["Faster R-CNN"]["checkpoint"]), device=device),
    }
    samples = pick_samples(coco, n)
    out_dir = fig_dir / "detector_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(samples), 2, figsize=(8, 3.1 * len(samples)), squeeze=False)
    for row, im in enumerate(samples):
        img = imread(image_dir / im["file_name"])
        gt_cls = names[gt[im["id"]][0][1]] if gt[im["id"]] else "-"
        panels = []
        for col, (model_name, pred) in enumerate(predictors.items()):
            vis = draw_detections(img, pred(img), names, gt[im["id"]], score_threshold=vis_threshold)
            panels.append(vis)
            ax = axes[row, col]
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{model_name}  |  GT: {gt_cls}", fontsize=9, color=TEXT_PRIMARY, loc="left")
            ax.axis("off")
        imwrite(out_dir / f"{Path(im['file_name']).stem}.jpg", np.hstack(panels))
    fig.suptitle(f"Sample {split} predictions (dashed = ground truth, score >= {vis_threshold:.2f})",
                 x=0.01, ha="left", fontsize=10, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_png = fig_dir / "detector_samples.png"
    fig.savefig(out_png, dpi=120, facecolor="white")
    plt.close(fig)
    return out_png


def compare(cfg: Mapping, paths: ProjectPaths, smoke_test: bool, vis_threshold: float | None = None,
            device: str | None = None) -> pd.DataFrame:
    det = detection_cfg(cfg, smoke_test)
    _, metrics_dir, fig_dir = paths.outputs(smoke_test)
    files = {"YOLOv8": metrics_dir / "yolo_metrics.json", "Faster R-CNN": metrics_dir / "faster_rcnn_metrics.json"}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing metrics {missing} - run train_yolo.py and train_faster_rcnn.py first")
    reports = {k: read_json(p) for k, p in files.items()}
    ordered = [reports["YOLOv8"], reports["Faster R-CNN"]]
    if len({(r["eval_split"], r["num_images"]) for r in ordered}) != 1:
        raise RuntimeError("The two reports were evaluated on different splits - re-run evaluation")

    df = build_table(ordered)
    df.to_csv(metrics_dir / "detector_comparison.csv", index=False)
    (metrics_dir / "detector_comparison.md").write_text(to_markdown(df, ordered), encoding="utf-8")
    plot_comparison(ordered, fig_dir / "yolo_vs_faster_rcnn.png")

    prepare_ultralytics(offline=smoke_test)
    device = device or det.get("device") or get_device(cfg["project"]["device"])
    thr = float(vis_threshold if vis_threshold is not None else det["conf_threshold"])
    samples = save_sample_predictions(cfg, paths, reports, fig_dir, device, thr, int(det.get("num_vis_samples", 6)))
    log.info("Wrote %s, %s, %s", metrics_dir / "detector_comparison.csv", fig_dir / "yolo_vs_faster_rcnn.png", samples)
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--vis-threshold", type=float, default=None, help="min score drawn in sample figures")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, smoke_test=args.smoke_test)
    df = compare(cfg, get_paths(cfg), args.smoke_test, args.vis_threshold, args.device)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
