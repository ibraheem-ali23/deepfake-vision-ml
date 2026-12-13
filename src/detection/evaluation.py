"""Detector-agnostic evaluation so YOLOv8 and Faster R-CNN are scored identically.

Both models are wrapped as predictors (see :mod:`src.detection.predictors`)
that return ``Detection`` objects for a BGR image. :func:`evaluate_detector`
runs a predictor over the images of a COCO split and reports

* ``map50`` / ``map50_95`` - COCO AP via ``pycocotools`` (101-point interpolation),
* ``precision`` / ``recall`` / ``f1`` - at a fixed confidence threshold with
  greedy one-to-one matching at IoU >= ``iou_threshold`` (class must match),
* ``mean_iou`` - mean IoU of those true-positive matches,
* ``fps`` - end-to-end images/second (pre-process + forward + NMS) at batch 1,
  after warm-up, on the device the predictor runs on.
"""

from __future__ import annotations

import contextlib
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import cv2
import numpy as np

from src.utils.io import imread, read_json


@dataclass
class Detection:
    box: np.ndarray  # [x1, y1, x2, y2] float pixels
    cls: int         # class index: 0 Real_Face, 1 Fake_Face
    score: float


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def load_ground_truth(coco_json: Path) -> tuple[dict, dict[int, list[tuple[np.ndarray, int]]]]:
    """Return (coco dict, {image_id: [(xyxy, class_index), ...]})."""
    coco = read_json(coco_json)
    gt: dict[int, list[tuple[np.ndarray, int]]] = {im["id"]: [] for im in coco["images"]}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gt[a["image_id"]].append((np.array([x, y, x + w, y + h], np.float32), int(a["category_id"]) - 1))
    return coco, gt


def coco_map(coco_json: Path, preds: list[dict]) -> dict:
    """mAP@0.5, mAP@0.5:0.95 and per-class AP@0.5 with pycocotools.
    ``preds`` use COCO result format (bbox xywh, category_id = class + 1)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_json))
    cat_ids = sorted(gt.getCatIds())
    names = {c["id"]: c["name"] for c in gt.loadCats(cat_ids)}
    if not preds:
        return {"map50": 0.0, "map50_95": 0.0, "per_class_ap50": {names[c]: 0.0 for c in cat_ids}}

    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(preds)
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    # precision array: [T iou thresholds, R recall pts, K classes, A areas, M maxDets]
    prec = ev.eval["precision"]
    per_class = {}
    for k, cid in enumerate(cat_ids):
        p = prec[0, :, k, 0, -1]
        p = p[p > -1]
        per_class[names[cid]] = round(float(p.mean()), 4) if p.size else 0.0
    return {
        "map50": round(max(0.0, float(ev.stats[1])), 4),
        "map50_95": round(max(0.0, float(ev.stats[0])), 4),
        "per_class_ap50": per_class,
    }


def operating_point_metrics(
    gt: Mapping[int, list[tuple[np.ndarray, int]]],
    dets: Mapping[int, list[Detection]],
    conf_threshold: float,
    iou_threshold: float,
) -> dict:
    """Precision / recall / F1 / mean IoU of TPs at one confidence threshold."""
    tp = fp = 0
    n_gt = sum(len(v) for v in gt.values())
    matched_ious: list[float] = []
    for image_id, gts in gt.items():
        kept = sorted((d for d in dets.get(image_id, []) if d.score >= conf_threshold), key=lambda d: -d.score)
        used = [False] * len(gts)
        if gts and kept:
            ious = iou_matrix(np.stack([d.box for d in kept]), np.stack([g[0] for g in gts]))
        for i, d in enumerate(kept):
            best, best_j = 0.0, -1
            for j, (_, gcls) in enumerate(gts):
                if not used[j] and gcls == d.cls and ious[i, j] > best:
                    best, best_j = float(ious[i, j]), j
            if best_j >= 0 and best >= iou_threshold:
                used[best_j] = True
                tp += 1
                matched_ious.append(best)
            else:
                fp += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": n_gt - tp,
        "num_gt": n_gt,
    }


def evaluate_detector(
    predict: Callable[[np.ndarray], list[Detection]],
    coco_json: Path,
    image_dir: Path,
    conf_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    warmup: int = 5,
    sync: Callable[[], None] | None = None,
) -> tuple[dict, dict[int, list[Detection]]]:
    """Run ``predict`` on every image of the split and compute all metrics.
    ``sync`` (e.g. ``torch.cuda.synchronize``) is called around timing so GPU
    work is fully counted. Returns (metrics, detections per image id)."""
    coco, gt = load_ground_truth(coco_json)
    images = coco["images"]
    if not images:
        raise RuntimeError(f"No images in {coco_json}")
    loaded = [(im["id"], imread(image_dir / im["file_name"])) for im in images]

    for _, img in loaded[: max(0, warmup)]:
        predict(img)
    sync and sync()

    dets: dict[int, list[Detection]] = {}
    elapsed = 0.0
    for image_id, img in loaded:
        t0 = time.perf_counter()
        out = predict(img)
        sync and sync()
        elapsed += time.perf_counter() - t0
        dets[image_id] = out

    coco_preds = [
        {
            "image_id": image_id,
            "category_id": d.cls + 1,
            "bbox": [float(d.box[0]), float(d.box[1]), float(d.box[2] - d.box[0]), float(d.box[3] - d.box[1])],
            "score": float(d.score),
        }
        for image_id, ds in dets.items()
        for d in ds
    ]
    metrics = {
        **coco_map(coco_json, coco_preds),
        **operating_point_metrics(gt, dets, conf_threshold, iou_threshold),
        "fps": round(len(loaded) / elapsed, 2) if elapsed > 0 else 0.0,
        "latency_ms": round(1000 * elapsed / len(loaded), 2),
        "num_images": len(loaded),
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
    }
    return metrics, dets


def count_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def model_size_report(model, checkpoint: Path | None) -> dict:
    """Parameter count, fp32 parameter size (fair across checkpoint formats) and
    on-disk checkpoint size."""
    n = count_parameters(model)
    out = {"params_m": round(n / 1e6, 3), "model_size_mb": round(n * 4 / 2**20, 2)}
    if checkpoint is not None and Path(checkpoint).exists():
        out["checkpoint_size_mb"] = round(Path(checkpoint).stat().st_size / 2**20, 2)
    return out


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
CLASS_COLORS_BGR = {0: (60, 180, 75), 1: (40, 40, 220)}  # Real green, Fake red
GT_COLOR_BGR = (255, 200, 0)


def draw_detections(
    img_bgr: np.ndarray,
    dets: Sequence[Detection],
    class_names: Mapping[int, str],
    gt: Sequence[tuple[np.ndarray, int]] = (),
    score_threshold: float = 0.5,
    max_dets: int = 5,
) -> np.ndarray:
    """Draw GT boxes (dashed cyan) and predictions with ``class score`` labels."""
    out = img_bgr.copy()
    thick = max(1, round(min(out.shape[:2]) / 240))
    for box, _ in gt:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        for i in range(x1, x2, 8):  # dashed outline
            cv2.line(out, (i, y1), (min(i + 4, x2), y1), GT_COLOR_BGR, thick)
            cv2.line(out, (i, y2), (min(i + 4, x2), y2), GT_COLOR_BGR, thick)
        for j in range(y1, y2, 8):
            cv2.line(out, (x1, j), (x1, min(j + 4, y2)), GT_COLOR_BGR, thick)
            cv2.line(out, (x2, j), (x2, min(j + 4, y2)), GT_COLOR_BGR, thick)
    shown = [d for d in sorted(dets, key=lambda d: -d.score) if d.score >= score_threshold][:max_dets]
    for d in shown:
        color = CLASS_COLORS_BGR.get(d.cls, (200, 200, 200))
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick + 1)
        text = f"{class_names.get(d.cls, d.cls)} {d.score:.2f}"
        scale = 0.4 * thick
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        ty = max(y1, th + base + 2)
        cv2.rectangle(out, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, -1)
        cv2.putText(out, text, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    if not shown:
        cv2.putText(out, f"no detections >= {score_threshold:.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out
