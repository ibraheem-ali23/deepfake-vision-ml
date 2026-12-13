"""Unified end-to-end inference: video -> faces -> temporal classifier -> explanations.

:class:`DeepfakeAnalyzer` ties the trained components together::

    sample T frames (same uniform sampling as training)
      -> detect faces with YOLOv8 or Faster R-CNN (one primary face per frame,
         interpolated over missed frames; classical face detector as fallback)
      -> aligned 224x224 face crops (same geometry and JPEG quality as training)
      -> temporal classifier (cnn_only | cnn_bilstm | cnn_bigru) -> P(fake)
      -> per-frame scores, Grad-CAM and ELA maps
      -> verdict, annotated video, result.json and frames.csv

Per-frame scores (``AnalysisResult.timeline()``):

* ``influence``   - occlusion: video logit minus the logit with that frame's
  features replaced by the mean of the other frames. Positive values push the
  verdict towards FAKE. Defined for every model.
* ``attention``   - temporal attention weight (Bi-LSTM / Bi-GRU).
* ``frame_fake_prob`` - per-frame P(fake) (``cnn_only``: its video logit is the
  mean of these frame logits).
* ``cam_energy``  - mean Grad-CAM activation of the frame (relative).
* ``ela_mean``    - mean error level of the face crop.

Usage::

    python -m src.pipeline.inference data/smoke/raw/fake/synthetic_fake_000.mp4 --smoke-test
    python -m src.pipeline.inference video.mp4 --detector faster_rcnn --classifier cnn_bigru
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping

import cv2
import numpy as np
import torch

from src.data.auto_labeler import aligned_square_crop, center_prior_box, clip_box, fill_missing, select_primary_faces
from src.data.extract_frames import discover_videos, read_sampled_frames
from src.data.face_detector import FaceDetection, build_face_detector
from src.data.forensics import error_level_analysis, to_display
from src.data.transforms import sequence_from_bgr
from src.detection.predictors import FasterRCNNPredictor, YoloPredictor, detection_cfg, prepare_ultralytics
from src.explainability.gradcam import (
    VideoGradCAM,
    face_region_map,
    overlay_cam,
    region_attribution,
    top_region_per_frame,
)
from src.models.architectures import MODEL_LABELS, MODEL_NAMES, load_classifier
from src.utils.config import ProjectPaths, get_paths, load_config
from src.utils.io import get_logger, read_json, write_json
from src.utils.seed import get_device

log = get_logger(__name__)

DETECTORS = {"yolo": "YOLOv8", "faster_rcnn": "Faster R-CNN"}
DETECTOR_FILES = {"yolo": "yolo_best.pt", "faster_rcnn": "faster_rcnn_best.pth"}
VERDICT_BGR = {"FAKE": (48, 114, 244), "REAL": (224, 125, 37)}  # #f47230 / #257de0
BOX_SOURCE_LABELS = {
    "detector": "detector",
    "interpolated": "interpolated",
    "face_detector": "classical face detector",
    "center_prior": "centre prior (no face found)",
}
Progress = Callable[[float, str], None]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class FrameResult:
    index: int                    # position in the sampled clip (0..T-1)
    frame_index: int              # frame number in the source video
    time_s: float
    box: list[float]              # [x1, y1, x2, y2] in source-frame pixels
    box_source: str               # detector | interpolated | face_detector | center_prior
    det_score: float | None
    det_class: str | None         # detector's own Real_Face / Fake_Face label
    influence: float
    attention: float | None = None
    frame_fake_prob: float | None = None
    cam_energy: float | None = None
    top_region: str | None = None
    ela_mean: float | None = None


@dataclass
class AnalysisResult:
    video_path: str
    verdict: str                  # REAL | FAKE
    prob_fake: float
    confidence: float             # probability of the verdict's class
    low_confidence: bool
    threshold: float
    detector: str
    classifier: str
    num_frames: int
    fps: float
    total_frames: int
    duration_s: float
    frames: list[FrameResult]
    face_sources: dict[str, int]
    regions: dict | None
    notes: list[str]
    timings_s: dict[str, float]
    checkpoints: dict[str, str]
    smoke_checkpoints: bool
    output_dir: str | None = None
    annotated_video: str | None = None
    # images, not serialised
    crops: list[np.ndarray] = field(default_factory=list, repr=False)
    gradcam: list[np.ndarray] | None = field(default=None, repr=False)
    ela: list[np.ndarray] | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("crops", "gradcam", "ela"):
            d.pop(k)
        return d

    def timeline(self):
        import pandas as pd

        return pd.DataFrame([asdict(f) for f in self.frames])


# ---------------------------------------------------------------------------
# Face localisation
# ---------------------------------------------------------------------------
def _primary_track(per_frame: list[list[FaceDetection]], w: int, h: int, min_side: float):
    """(boxes, known-mask, chosen detections) or None if nothing was found."""
    chosen = select_primary_faces(per_frame, min_side)
    if all(c is None for c in chosen):
        return None
    boxes, known = fill_missing([c.box if c is not None else None for c in chosen])
    return [clip_box(b, w, h) for b in boxes], known, chosen


def locate_faces(frames: list[np.ndarray], detector: Callable, conf: float, fd_cfg: Mapping,
                 fallback: Callable[[], object] | None, class_names: Mapping[int, str]) -> dict:
    """One face box per sampled frame from a trained detector (YOLO / Faster R-CNN),
    with interpolation over misses. If the detector finds no face above ``conf``
    in any frame, the classical face detector is tried, then a centre prior."""
    h, w = frames[0].shape[:2]
    min_side = float(fd_cfg.get("min_face_frac", 0.05)) * min(w, h)
    det_out = [[d for d in detector(f) if d.score >= conf] for f in frames]
    faces = [[FaceDetection(d.box.astype(np.float32), float(d.score)) for d in dets] for dets in det_out]
    track = _primary_track(faces, w, h, min_side)
    if track is not None:
        boxes, known, chosen = track
        classes = []
        for dets, fl, c in zip(det_out, faces, chosen):
            j = next((i for i, f in enumerate(fl) if f is c), None)  # identity: dataclass == compares arrays
            classes.append(class_names.get(dets[j].cls) if j is not None else None)
        return {"boxes": boxes, "sources": ["detector" if k else "interpolated" for k in known],
                "scores": [round(c.score, 4) if c is not None else None for c in chosen], "classes": classes,
                "used": "detector"}

    if fallback is not None:
        fd = fallback()
        track = _primary_track([fd.detect(f) for f in frames], w, h, min_side)
        if track is not None:
            boxes, known, chosen = track
            return {"boxes": boxes, "sources": ["face_detector" if k else "interpolated" for k in known],
                    "scores": [round(c.score, 4) if c is not None else None for c in chosen],
                    "classes": [None] * len(frames), "used": "face_detector"}

    box = clip_box(center_prior_box(w, h), w, h)
    return {"boxes": [box] * len(frames), "sources": ["center_prior"] * len(frames), "scores": [None] * len(frames),
            "classes": [None] * len(frames), "used": "center_prior"}


def jpeg_roundtrip(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


# ---------------------------------------------------------------------------
# Per-frame scores
# ---------------------------------------------------------------------------
@torch.inference_mode()
def classify_clip(model: torch.nn.Module, x: torch.Tensor) -> dict:
    """Video logit plus per-frame scores for one clip ``(T, 3, H, W)``."""
    feats = model.frame_features(x.unsqueeze(0))          # (1, T, F)
    out = model.classify(feats)
    logit = float(out["logit"][0])
    f = feats[0]
    t = f.shape[0]
    # occlusion: replace frame t by the mean of the other frames, one batch of T clips
    others_mean = (f.sum(0, keepdim=True) - f) / max(t - 1, 1)  # (T, F)
    batch = f.unsqueeze(0).repeat(t, 1, 1)
    batch[torch.arange(t), torch.arange(t)] = others_mean
    influence = logit - model.classify(batch)["logit"].float().cpu().numpy()
    res = {"logit": logit, "prob_fake": 1 / (1 + math.exp(-logit)), "influence": influence.astype(float).tolist(),
           "attention": None, "frame_fake_prob": None}
    if "attention" in out:
        res["attention"] = out["attention"][0].float().cpu().numpy().astype(float).tolist()
    if "frame_logits" in out:
        res["frame_fake_prob"] = torch.sigmoid(out["frame_logits"][0]).float().cpu().numpy().astype(float).tolist()
    return res


# ---------------------------------------------------------------------------
# Annotated video
# ---------------------------------------------------------------------------
def _text(img, s, org, scale, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _badge(img, verdict: str, confidence: float, subtitle: str, scale: float) -> None:
    color = VERDICT_BGR[verdict]
    title = f"{verdict}  {100 * confidence:.1f}%"
    fs, pad = 0.75 * scale, int(8 * scale)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    (sw, sh), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.42 * scale, 1)
    x0, y0 = pad, pad
    w, h = max(tw, sw) + 2 * pad, th + sh + 3 * pad
    over = img.copy()
    cv2.rectangle(over, (x0, y0), (x0 + w, y0 + h), (25, 25, 25), -1)
    cv2.addWeighted(over, 0.72, img, 0.28, 0, img)
    cv2.rectangle(img, (x0, y0), (x0 + int(4 * scale), y0 + h), color, -1)
    _text(img, title, (x0 + pad, y0 + pad + th), fs, (255, 255, 255), 2)
    _text(img, subtitle, (x0 + pad, y0 + 2 * pad + th + sh), 0.42 * scale, (210, 210, 210))


def _timeline_strip(width: int, height: int, values: np.ndarray, sample_pos: np.ndarray, playhead: float) -> np.ndarray:
    """Bars of per-frame influence (orange: towards FAKE, blue: towards REAL)."""
    strip = np.full((height, width, 3), 248, np.uint8)
    mid = height // 2
    cv2.line(strip, (0, mid), (width, mid), (210, 210, 210), 1)
    vmax = float(np.abs(values).max()) or 1.0
    bw = max(2, int(width / max(len(values), 1) * 0.6))
    for v, p in zip(values, sample_pos):
        x = int(p * (width - bw))
        hh = int(abs(v) / vmax * (mid - 4))
        color = VERDICT_BGR["FAKE"] if v > 0 else VERDICT_BGR["REAL"]
        y1, y2 = (mid - hh, mid) if v > 0 else (mid, mid + hh)
        cv2.rectangle(strip, (x, y1), (x + bw, y2), color, -1)
    px = int(playhead * (width - 1))
    cv2.line(strip, (px, 0), (px, height), (25, 25, 25), 2)
    return strip


def render_annotated_video(video_path: Path, out_stem: Path, frame_indices: list[int], boxes: list[np.ndarray],
                           sources: list[str], verdict: str, confidence: float, subtitle: str,
                           influence: list[float], panels: list[np.ndarray], panel_title: str,
                           inf_cfg: Mapping) -> Path | None:
    """Re-encode the whole video with the face box, verdict badge, a side panel
    (Grad-CAM of the nearest sampled frame) and an influence timeline strip."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or (max(frame_indices) + 1)
    stride = max(1, math.ceil(total / int(inf_cfg.get("max_video_frames", 1800))))
    ok, frame = cap.read()
    if not ok:
        return None
    h0, w0 = frame.shape[:2]
    max_h = int(inf_cfg.get("max_video_height", 480))
    s = min(max_h, max(h0, 360)) / h0  # small videos are upscaled so the overlay text stays legible
    fh, fw = int(round(h0 * s)) // 2 * 2, int(round(w0 * s)) // 2 * 2
    strip_h = max(40, fh // 8) // 2 * 2
    cw, ch = fw + fh, fh + strip_h
    scale = max(0.6, fh / 360)

    codec = str(inf_cfg.get("video_codec", "VP80"))
    candidates = [(codec, ".webm" if codec.startswith("VP") else ".mp4"), ("mp4v", ".mp4")]
    writer, out_path = None, None
    for cc, ext in candidates:
        out_path = out_stem.with_suffix(ext)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*cc), fps / stride, (cw, ch))
        if writer.isOpened():
            break
        writer.release()
        writer = None
    if writer is None:
        log.warning("No usable video encoder; annotated video skipped")
        return None

    idx_arr = np.asarray(frame_indices, np.float64)
    box_arr = np.stack(boxes).astype(np.float64)
    pos = idx_arr / max(total - 1, 1)
    infl = np.asarray(influence, np.float64)
    panel_cache: dict[int, np.ndarray] = {}
    i = 0
    while ok:
        if i % stride == 0:
            k = int(np.argmin(np.abs(idx_arr - i)))
            box = np.array([np.interp(i, idx_arr, box_arr[:, j]) for j in range(4)]) * s
            img = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            color = VERDICT_BGR[verdict]
            p1, p2 = tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:])
            cv2.rectangle(img, p1, p2, color, max(2, int(2 * scale)), cv2.LINE_AA)
            if sources[k] != "detector":  # say where the box came from when it is not a detection
                label = BOX_SOURCE_LABELS.get(sources[k], sources[k])
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, 1)
                y = min(fh - 4, p2[1] + lh + int(8 * scale))
                cv2.rectangle(img, (p1[0], y - lh - int(5 * scale)), (p1[0] + lw + int(8 * scale), y + int(4 * scale)),
                              (25, 25, 25), -1)
                _text(img, label, (p1[0] + int(4 * scale), y), 0.4 * scale)
            _badge(img, verdict, confidence, subtitle, scale)

            if k not in panel_cache:
                pnl = cv2.resize(panels[k], (fh, fh), interpolation=cv2.INTER_LINEAR)
                band = pnl.copy()
                cv2.rectangle(band, (0, 0), (fh, int(26 * scale)), (25, 25, 25), -1)
                cv2.addWeighted(band, 0.7, pnl, 0.3, 0, pnl)
                _text(pnl, f"{panel_title}  |  frame {frame_indices[k]}", (int(8 * scale), int(18 * scale)), 0.45 * scale)
                panel_cache[k] = pnl
            canvas = np.empty((ch, cw, 3), np.uint8)
            canvas[:fh, :fw] = img
            canvas[:fh, fw:] = panel_cache[k]
            canvas[fh:] = _timeline_strip(cw, strip_h, infl, pos, i / max(total - 1, 1))
            writer.write(canvas)
        i += 1
        ok, frame = cap.read()
    cap.release()
    writer.release()
    return out_path


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------
class DeepfakeAnalyzer:
    """Load-once, analyse-many wrapper around the trained detector and classifier
    checkpoints. Models are loaded lazily and cached per name."""

    def __init__(self, cfg: Mapping | None = None, smoke_test: bool = False, device: str | None = None,
                 checkpoint_dir: Path | None = None, output_root: Path | None = None):
        self.cfg = cfg if cfg is not None else load_config(smoke_test=smoke_test)
        self.paths: ProjectPaths = get_paths(self.cfg)
        self.smoke_test = smoke_test
        self.ckpt_dir = Path(checkpoint_dir) if checkpoint_dir else self.paths.outputs(smoke_test)[0]
        self.device = device or ("cpu" if smoke_test else get_device(self.cfg["project"].get("device", "auto")))
        self.inf = dict(self.cfg.get("inference", {}))
        self.output_root = Path(output_root) if output_root else self.paths.root / self.inf.get("output_dir", "runs/inference")
        self.det_cfg = detection_cfg(self.cfg, smoke_test)
        self._detectors: dict[str, Callable] = {}
        self._classifiers: dict[str, tuple[torch.nn.Module, dict]] = {}
        self._face_detector = None

    # -- checkpoints ------------------------------------------------------
    def detector_checkpoint(self, name: str) -> Path:
        return self.ckpt_dir / DETECTOR_FILES[name]

    def classifier_checkpoint(self, name: str) -> Path:
        return self.ckpt_dir / f"classifier_{name}_best.pth"

    def available(self) -> dict[str, dict[str, bool]]:
        return {"detectors": {k: self.detector_checkpoint(k).is_file() for k in DETECTORS},
                "classifiers": {k: self.classifier_checkpoint(k).is_file() for k in MODEL_NAMES}}

    def _detector(self, name: str) -> Callable:
        if name not in DETECTORS:
            raise ValueError(f"Unknown detector '{name}'. Choose from {list(DETECTORS)}")
        if name not in self._detectors:
            ckpt = self.detector_checkpoint(name)
            if not ckpt.is_file():
                raise FileNotFoundError(f"{DETECTORS[name]} checkpoint not found: {ckpt}")
            if name == "yolo":
                prepare_ultralytics(offline=True)
                self._detectors[name] = YoloPredictor(ckpt, self.device, imgsz=int(self.det_cfg["yolo"]["imgsz"]))
            else:
                self._detectors[name] = FasterRCNNPredictor(ckpt, self.device)
        return self._detectors[name]

    def _classifier(self, name: str) -> tuple[torch.nn.Module, dict]:
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown classifier '{name}'. Choose from {MODEL_NAMES}")
        if name not in self._classifiers:
            ckpt = self.classifier_checkpoint(name)
            if not ckpt.is_file():
                raise FileNotFoundError(f"{MODEL_LABELS[name]} checkpoint not found: {ckpt}")
            self._classifiers[name] = load_classifier(ckpt, self.device)
        return self._classifiers[name]

    def _fallback_face_detector(self):
        if self._face_detector is None:
            self._face_detector = build_face_detector(self.cfg["face_detection"], self.paths.face_detector_weights)
        return self._face_detector

    # -- main entry point -------------------------------------------------
    def analyze(self, video_path: str | Path, detector: str = "yolo", classifier: str = "cnn_bilstm",
                enable_gradcam: bool = True, enable_ela: bool = True, make_video: bool = True,
                output_dir: Path | None = None, progress: Progress | None = None) -> AnalysisResult:
        video_path = Path(video_path)
        step = progress or (lambda _f, _m: None)
        timings: dict[str, float] = {}
        notes: list[str] = []
        cfg, fd_cfg = self.cfg, self.cfg["face_detection"]

        t0 = time.perf_counter()
        step(0.02, "Loading models")
        det = self._detector(detector)
        model, meta = self._classifier(classifier)
        threshold = float(meta.get("threshold", 0.5))
        timings["load_models"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        step(0.10, "Sampling frames")
        n = int(meta["num_frames"])
        frames, indices, total, fps = read_sampled_frames(video_path, n)
        timings["sample_frames"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        step(0.20, f"Detecting faces ({DETECTORS[detector]})")
        conf = float(self.det_cfg.get("conf_threshold", 0.5))
        names = {int(k): v for k, v in cfg["detection_classes"].items()}
        fallback = self._fallback_face_detector if self.inf.get("face_fallback", True) else None
        loc = locate_faces(frames, det, conf, fd_cfg, fallback, names)
        timings["detect_faces"] = time.perf_counter() - t0
        if loc["used"] == "face_detector":
            notes.append(f"{DETECTORS[detector]} found no face above confidence {conf:.2f}; "
                         "face boxes come from the classical face detector.")
        elif loc["used"] == "center_prior":
            notes.append("No face was detected in any sampled frame; a centred crop was classified instead.")
        n_interp = loc["sources"].count("interpolated")
        if n_interp:
            notes.append(f"{n_interp} of {n} face boxes were interpolated from neighbouring frames.")

        t0 = time.perf_counter()
        step(0.35, "Cropping faces")
        size, margin = int(fd_cfg.get("crop_size", 224)), float(fd_cfg.get("crop_margin", 0.3))
        crops = [aligned_square_crop(f, b, size, margin, 0.0) for f, b in zip(frames, loc["boxes"])]
        if self.inf.get("match_training_jpeg", True):
            q = int(cfg["data"].get("jpeg_quality", 95))
            crops = [jpeg_roundtrip(c, q) for c in crops]
        x = sequence_from_bgr(crops, cfg).to(self.device)
        timings["crop_faces"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        step(0.45, f"Classifying ({MODEL_LABELS[classifier]})")
        cls = classify_clip(model, x)
        timings["classify"] = time.perf_counter() - t0
        p = cls["prob_fake"]
        verdict = "FAKE" if p >= threshold else "REAL"
        confidence = p if verdict == "FAKE" else 1 - p
        low = confidence < float(self.inf.get("low_confidence", 0.65))

        overlays = cams = regions = top_regions = cam_energy = None
        if enable_gradcam:
            t0 = time.perf_counter()
            step(0.60, "Computing Grad-CAM")
            res = VideoGradCAM(model)(x, target="predicted", threshold=threshold)
            cams, cam_energy = res.cams, res.frame_energy
            alpha = float(self.inf.get("gradcam_alpha", 0.55))
            overlays = [overlay_cam(c, m, alpha) for c, m in zip(crops, cams)]
            rmap = face_region_map(size, margin)
            regions = region_attribution(cams, rmap)
            top_regions = top_region_per_frame(cams, rmap)
            timings["gradcam"] = time.perf_counter() - t0

        ela_maps = ela_means = None
        if enable_ela:
            t0 = time.perf_counter()
            step(0.70, "Error level analysis")
            q = int(cfg.get("forensics", {}).get("ela_quality", 90))
            raw = [error_level_analysis(c, q) for c in crops]
            ela_means = [float(r.mean()) for r in raw]
            ela_maps = [to_display(r, colormap=cv2.COLORMAP_INFERNO) for r in raw]
            timings["ela"] = time.perf_counter() - t0

        frame_results = []
        for k in range(n):
            frame_results.append(FrameResult(
                index=k, frame_index=int(indices[k]), time_s=round(indices[k] / fps, 3) if fps else 0.0,
                box=[round(float(v), 1) for v in loc["boxes"][k]], box_source=loc["sources"][k],
                det_score=loc["scores"][k], det_class=loc["classes"][k], influence=round(cls["influence"][k], 5),
                attention=None if cls["attention"] is None else round(cls["attention"][k], 5),
                frame_fake_prob=None if cls["frame_fake_prob"] is None else round(cls["frame_fake_prob"][k], 5),
                cam_energy=None if cam_energy is None else round(float(cam_energy[k]), 6),
                top_region=None if top_regions is None else top_regions[k],
                ela_mean=None if ela_means is None else round(ela_means[k], 4)))

        smoke_ckpt = bool(meta.get("smoke_test", False))
        if smoke_ckpt:
            notes.insert(0, "Smoke-test checkpoints (synthetic data, random initialisation, 2 epochs): the "
                            "pipeline runs end to end, but the verdict is not meaningful.")
        if low:
            notes.append(f"Low confidence ({100 * confidence:.1f}%): treat this verdict as uncertain.")
        sources = {s: loc["sources"].count(s) for s in dict.fromkeys(loc["sources"])}

        result = AnalysisResult(
            video_path=str(video_path), verdict=verdict, prob_fake=round(p, 5), confidence=round(confidence, 5),
            low_confidence=low, threshold=threshold, detector=detector, classifier=classifier, num_frames=n,
            fps=round(fps, 3), total_frames=int(total), duration_s=round(total / fps, 2) if fps else 0.0,
            frames=frame_results, face_sources=sources, regions=regions, notes=notes, timings_s={},
            checkpoints={"detector": self.detector_checkpoint(detector).as_posix(),
                         "classifier": self.classifier_checkpoint(classifier).as_posix()},
            smoke_checkpoints=smoke_ckpt, crops=crops, gradcam=overlays, ela=ela_maps)

        out_dir = Path(output_dir) if output_dir else self.output_root / (
            f"{video_path.stem}_{detector}_{classifier}_{datetime.now():%Y%m%d-%H%M%S}")
        out_dir.mkdir(parents=True, exist_ok=True)
        result.output_dir = str(out_dir)
        if make_video:
            t0 = time.perf_counter()
            step(0.80, "Rendering annotated video")
            panels = overlays if overlays is not None else crops
            subtitle = f"{MODEL_LABELS[classifier]}  |  {DETECTORS[detector]}"
            vid = render_annotated_video(video_path, out_dir / "annotated", indices, loc["boxes"], loc["sources"],
                                         verdict, confidence, subtitle, cls["influence"], panels,
                                         "Grad-CAM" if overlays is not None else "Face crop", self.inf)
            result.annotated_video = None if vid is None else str(vid)
            timings["render_video"] = time.perf_counter() - t0

        result.timings_s = {k: round(v, 3) for k, v in timings.items()}
        write_json(out_dir / "result.json", result.to_dict())
        result.timeline().to_csv(out_dir / "frames.csv", index=False)
        step(1.0, "Done")
        return result


# ---------------------------------------------------------------------------
# Sample videos for the demo
# ---------------------------------------------------------------------------
def list_sample_videos(cfg: Mapping) -> list[dict]:
    """Videos under the configured raw folder, with their label and split
    (``test`` videos were never seen during training)."""
    paths = get_paths(cfg)
    exts = cfg["data"].get("video_extensions", [".mp4"])
    try:
        videos = discover_videos(paths.raw, list(cfg["data"]["classes"]), exts)
    except ValueError:
        return []
    split_of: dict[str, str] = {}
    if paths.splits.is_file():
        for split, ids in read_json(paths.splits).get("splits", {}).items():
            split_of.update({i: split for i in ids})
    for v in videos:
        v["path"] = str(paths.raw / v["source"])
        v["split"] = split_of.get(v["video_id"], "unassigned")
    return videos


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true", help="use the smoke-test checkpoints")
    ap.add_argument("--detector", choices=list(DETECTORS), default=None)
    ap.add_argument("--classifier", choices=MODEL_NAMES, default=None)
    ap.add_argument("--no-gradcam", action="store_true")
    ap.add_argument("--no-ela", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, smoke_test=args.smoke_test)
    inf = cfg.get("inference", {})
    analyzer = DeepfakeAnalyzer(cfg, smoke_test=args.smoke_test, device=args.device)
    res = analyzer.analyze(args.video, args.detector or inf.get("default_detector", "yolo"),
                           args.classifier or inf.get("default_classifier", "cnn_bilstm"),
                           not args.no_gradcam, not args.no_ela, not args.no_video, args.out,
                           progress=lambda f, m: log.info("[%3d%%] %s", int(100 * f), m))
    print(json.dumps({k: v for k, v in res.to_dict().items() if k != "frames"}, indent=2))
    with open(Path(res.output_dir) / "frames.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    print(f"\n{len(rows) - 1} frame rows -> {Path(res.output_dir) / 'frames.csv'}")


if __name__ == "__main__":
    main()
