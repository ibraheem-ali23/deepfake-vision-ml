"""Auto-label sampled frames: primary-face tracking, aligned crops, and
object-detection annotations in YOLO and COCO formats.

Inputs : ``frames/manifest.json`` written by :mod:`src.data.extract_frames`.
Outputs:

(a) ``faces/<split>/<label>/<video_id>/frame_XX.jpg`` - 224x224 aligned face
    crops (one sequence per video) + ``faces/manifest.json``.
(b) ``detection_yolo/`` - ``images/<split>``, ``labels/<split>``, ``data.yaml``
    (classes 0 Real_Face, 1 Fake_Face) for Ultralytics YOLOv8.
    ``detection_coco/`` - ``images/<split>``, ``annotations/instances_<split>.json``
    for torchvision Faster R-CNN. COCO ``category_id = class_index + 1`` because
    torchvision reserves label 0 for background.

Both detection datasets reuse the video-level split from ``splits.json``, so
YOLO and Faster R-CNN are trained and evaluated on exactly the same frames.

Primary face selection
----------------------
All frames of a video are detected first. A reference box is the median of the
per-frame best (area x score) detections; each frame then keeps the detection
best matching that reference, which suppresses spurious detections and keeps
one identity across the sequence. Missed frames are filled by linear
interpolation from neighbouring detections (``source="interpolated"``); a video
with no detection at all gets a centred prior box (``source="fallback"``).
Every box records its source so noisy labels can be filtered.

Usage::

    python -m src.data.auto_labeler
    python -m src.data.auto_labeler --smoke-test
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.data.face_detector import FaceDetection, FaceDetector, build_face_detector
from src.utils.config import ProjectPaths, get_paths, load_config
from src.utils.io import get_logger, imread, imwrite, link_or_copy, read_json, rel_posix, reset_dir, write_json

log = get_logger(__name__)

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def eye_angle_deg(landmarks: np.ndarray | None) -> float | None:
    """In-plane roll from the two eye landmarks (YuNet order: right eye, left eye)."""
    if landmarks is None:
        return None
    (rx, ry), (lx, ly) = landmarks[0], landmarks[1]
    return math.degrees(math.atan2(ly - ry, lx - rx))


def select_primary_faces(per_frame: list[list[FaceDetection]], min_side: float) -> list[FaceDetection | None]:
    """Pick one consistent face per frame (see module docstring)."""
    per_frame = [[d for d in dets if min(d.box[2] - d.box[0], d.box[3] - d.box[1]) >= min_side] for dets in per_frame]
    anchors = [max(dets, key=lambda d: d.area * d.score) for dets in per_frame if dets]
    if not anchors:
        return [None] * len(per_frame)
    ref = np.median(np.stack([a.box for a in anchors]), axis=0)
    max_area = max(d.area for dets in per_frame for d in dets)

    chosen: list[FaceDetection | None] = []
    for dets in per_frame:
        if not dets:
            chosen.append(None)
            continue
        chosen.append(max(dets, key=lambda d: box_iou(d.box, ref) + 0.5 * d.score * d.area / max_area))
    return chosen


def fill_missing(values: list[np.ndarray | None]) -> tuple[list[np.ndarray], list[bool]]:
    """Linearly interpolate missing entries (edges copy the nearest known value).
    Returns the filled list and a mask of which entries were known."""
    known = [i for i, v in enumerate(values) if v is not None]
    mask = [v is not None for v in values]
    if not known:
        raise ValueError("no known values to interpolate from")
    xs = np.array(known, dtype=np.float64)
    ys = np.stack([values[i] for i in known]).astype(np.float64)
    grid = np.arange(len(values), dtype=np.float64)
    filled = np.stack([np.interp(grid, xs, ys[:, j]) for j in range(ys.shape[1])], axis=1)
    return [row.astype(np.float32) for row in filled], mask


def center_prior_box(w: int, h: int, frac: float = 0.5) -> np.ndarray:
    s = frac * min(w, h)
    cx, cy = w / 2, h / 2
    return np.array([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], np.float32)


def aligned_square_crop(img: np.ndarray, box: np.ndarray, size: int, margin: float, angle_deg: float = 0.0) -> np.ndarray:
    """Square crop around ``box`` expanded by ``margin``, rotated by ``angle_deg``
    to level the eyes, resized to ``size``. A single affine warp; regions outside
    the frame are zero-padded so the face is never distorted."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(box[2] - box[0], box[3] - box[1]) * (1 + 2 * margin)
    m = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle_deg), size / float(side))
    m[0, 2] += size / 2 - cx
    m[1, 2] += size / 2 - cy
    return cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def clip_box(box: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.clip(box, 0, [w, h, w, h]).astype(np.float32)


# ---------------------------------------------------------------------------
# Per-video labelling
# ---------------------------------------------------------------------------
def label_video(frames: list[np.ndarray], detector: FaceDetector, fd_cfg: Mapping) -> dict:
    """Return per-frame boxes, sources, scores and roll angles for one video."""
    h, w = frames[0].shape[:2]
    raw = [detector.detect(f) for f in frames]
    min_side = float(fd_cfg.get("min_face_frac", 0.05)) * min(w, h)
    primary = select_primary_faces(raw, min_side)

    if all(p is None for p in primary):
        boxes = [center_prior_box(w, h)] * len(frames)
        sources = ["fallback"] * len(frames)
        angles = [0.0] * len(frames)
        scores = [0.0] * len(frames)
    else:
        boxes, known = fill_missing([p.box if p is not None else None for p in primary])
        sources = ["detected" if k else "interpolated" for k in known]
        scores = [round(p.score, 4) if p is not None else 0.0 for p in primary]
        angles = [0.0] * len(frames)
        if fd_cfg.get("align_with_landmarks", True) and detector.provides_landmarks:
            raw_angles = [eye_angle_deg(p.landmarks) if p is not None else None for p in primary]
            if any(a is not None for a in raw_angles):
                # interpolate roll too, so missed frames don't snap back to 0 deg
                filled, _ = fill_missing([np.array([a], np.float32) if a is not None else None for a in raw_angles])
                angles = [float(a[0]) for a in filled]

    boxes = [clip_box(b, w, h) for b in boxes]
    return {"boxes": boxes, "sources": sources, "scores": scores, "angles": angles, "size_wh": (w, h)}


# ---------------------------------------------------------------------------
# Detection-format writers
# ---------------------------------------------------------------------------
def yolo_line(cls: int, box: np.ndarray, w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    vals = np.clip([cx, cy, bw, bh], 0.0, 1.0)
    return f"{cls} " + " ".join(f"{v:.6f}" for v in vals)


class CocoBuilder:
    def __init__(self, class_map: Mapping[int, str]):
        self.categories = [{"id": int(k) + 1, "name": v, "supercategory": "face"} for k, v in sorted(class_map.items())]
        self.images: list[dict] = []
        self.annotations: list[dict] = []

    def add(self, file_name: str, w: int, h: int, cls: int, box: np.ndarray, extra: Mapping) -> None:
        image_id = len(self.images) + 1
        self.images.append({"id": image_id, "file_name": file_name, "width": w, "height": h, **extra})
        x1, y1, x2, y2 = (float(v) for v in box)
        bw, bh = x2 - x1, y2 - y1
        self.annotations.append(
            {
                "id": len(self.annotations) + 1,
                "image_id": image_id,
                "category_id": int(cls) + 1,
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
                "segmentation": [],
                "source": extra.get("box_source"),
            }
        )

    def to_dict(self, split: str) -> dict:
        return {
            "info": {
                "description": f"Deepfake face detection - {split} split (auto-labelled)",
                "date_created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "note": "category_id = YOLO class index + 1 (0 reserved for background)",
            },
            "licenses": [],
            "images": self.images,
            "annotations": self.annotations,
            "categories": self.categories,
        }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_auto_labeling(cfg: Mapping, paths: ProjectPaths) -> dict:
    fd_cfg = cfg["face_detection"]
    class_map = {int(k): v for k, v in cfg["detection_classes"].items()}
    crop_size = int(fd_cfg.get("crop_size", 224))
    margin = float(fd_cfg.get("crop_margin", 0.3))
    link_mode = fd_cfg.get("link_mode", "hardlink")
    exportable = {"detected"}
    if fd_cfg.get("export_interpolated_boxes", True):
        exportable.add("interpolated")
    if fd_cfg.get("export_fallback_boxes", False):
        exportable.add("fallback")

    frames_manifest_path = paths.frames_manifest()
    if not frames_manifest_path.exists():
        raise FileNotFoundError(f"{frames_manifest_path} not found - run src.data.extract_frames first")
    frames_manifest = read_json(frames_manifest_path)

    detector = build_face_detector(fd_cfg, paths.face_detector_weights)

    for d in (paths.faces, paths.detection_yolo, paths.detection_coco):
        reset_dir(d)
    for s in SPLITS:
        (paths.detection_yolo / "images" / s).mkdir(parents=True)
        (paths.detection_yolo / "labels" / s).mkdir(parents=True)
        (paths.detection_coco / "images" / s).mkdir(parents=True)
    (paths.detection_coco / "annotations").mkdir(parents=True)

    coco = {s: CocoBuilder(class_map) for s in SPLITS}
    face_records: list[dict] = []
    source_counts: Counter = Counter()
    det_counts = {s: Counter() for s in SPLITS}
    skipped_frames = 0

    for rec in tqdm(frames_manifest["videos"], desc="auto-label", unit="video"):
        split, label, vid, cls = rec["split"], rec["label"], rec["video_id"], int(rec["label_idx"])
        frame_paths = [paths.frames / f for f in rec["frames"]]
        frames = [imread(p) for p in frame_paths]
        res = label_video(frames, detector, fd_cfg)
        w, h = res["size_wh"]
        source_counts.update(res["sources"])

        out_dir = paths.faces / split / label / vid
        crop_rel: list[str] = []
        for k, (frame, box, ang, src, fpath) in enumerate(zip(frames, res["boxes"], res["angles"], res["sources"], frame_paths)):
            crop = aligned_square_crop(frame, box, crop_size, margin, ang)
            cpath = out_dir / f"frame_{k:02d}.jpg"
            imwrite(cpath, crop, cfg["data"].get("jpeg_quality", 95))
            crop_rel.append(rel_posix(cpath, paths.faces))

            if src not in exportable:
                skipped_frames += 1  # unlabelled face -> leave the frame out entirely
                continue
            img_name = f"{vid}__frame_{k:02d}.jpg"
            link_or_copy(fpath, paths.detection_yolo / "images" / split / img_name, link_mode)
            (paths.detection_yolo / "labels" / split / f"{vid}__frame_{k:02d}.txt").write_text(
                yolo_line(cls, box, w, h) + "\n", encoding="utf-8"
            )
            link_or_copy(fpath, paths.detection_coco / "images" / split / img_name, link_mode)
            coco[split].add(
                img_name, w, h, cls, box,
                {"video_id": vid, "frame_index": rec["frame_indices"][k], "box_source": src},
            )
            det_counts[split][class_map[cls]] += 1

        n_det = res["sources"].count("detected")
        face_records.append(
            {
                "video_id": vid,
                "label": label,
                "label_idx": cls,
                "split": split,
                "num_frames": len(crop_rel),
                "frames": crop_rel,
                "boxes_xyxy": [[round(float(v), 2) for v in b] for b in res["boxes"]],
                "box_sources": res["sources"],
                "scores": res["scores"],
                "roll_deg": [round(a, 2) for a in res["angles"]],
                "detection_rate": round(n_det / len(frames), 4),
            }
        )

    # --- write annotation files -------------------------------------------
    for s in SPLITS:
        write_json(paths.detection_coco / "annotations" / f"instances_{s}.json", coco[s].to_dict(s))

    data_yaml = {
        "path": paths.detection_yolo.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_map),
        "names": {int(k): v for k, v in sorted(class_map.items())},
    }
    with (paths.detection_yolo / "data.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data_yaml, fh, sort_keys=False)

    total = sum(source_counts.values())
    stats = {
        "backend": detector.name,
        "frames_total": total,
        "box_sources": dict(source_counts),
        "detection_rate": round(source_counts["detected"] / total, 4) if total else 0.0,
        "videos_without_any_detection": [r["video_id"] for r in face_records if r["detection_rate"] == 0.0],
        "detection_frames_exported": {s: dict(c) for s, c in det_counts.items()},
        "detection_frames_skipped": skipped_frames,
        "exported_box_sources": sorted(exportable),
    }
    write_json(
        paths.faces_manifest(),
        {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "crop_size": crop_size,
            "crop_margin": margin,
            "root": "frame paths are relative to this manifest's folder",
            "stats": stats,
            "videos": face_records,
        },
    )
    log.info(
        "Auto-labelling done: backend=%s detection_rate=%.1f%% sources=%s exported=%s",
        stats["backend"], 100 * stats["detection_rate"], stats["box_sources"], stats["detection_frames_exported"],
    )
    if stats["videos_without_any_detection"]:
        log.warning("%d video(s) had no detections and use a centre prior: %s",
                    len(stats["videos_without_any_detection"]), stats["videos_without_any_detection"][:10])
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--backend", choices=["auto", "yunet", "ssd", "haar"], default=None)
    args = ap.parse_args(argv)
    overrides = {"face_detection": {"backend": args.backend}} if args.backend else None
    cfg = load_config(args.config, overrides=overrides, smoke_test=args.smoke_test)
    run_auto_labeling(cfg, get_paths(cfg))


if __name__ == "__main__":
    main()
