"""Model builders and inference wrappers shared by training, evaluation and the
comparison script. Every predictor maps a BGR ``np.ndarray`` to a list of
:class:`~src.detection.evaluation.Detection` with class indices 0/1."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import torch

from src.detection.evaluation import Detection

FASTER_RCNN_ARCHS = (
    "fasterrcnn_mobilenet_v3_large_fpn",
    "fasterrcnn_mobilenet_v3_large_320_fpn",
    "fasterrcnn_resnet50_fpn",
    "fasterrcnn_resnet50_fpn_v2",
)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def detection_cfg(cfg: Mapping, smoke_test: bool) -> dict:
    """``cfg['detection']`` with the smoke-test overrides applied."""
    det = copy.deepcopy(dict(cfg["detection"]))
    if not smoke_test:
        return det
    s = det.get("smoke", {})
    y, f = det["yolo"], det["faster_rcnn"]
    y.update(epochs=s["epochs"], batch=s["batch"], imgsz=s["imgsz"], workers=s["workers"], model=s["yolo_model"],
             amp=False, cache=False, patience=s["epochs"])
    f.update(epochs=s["epochs"], batch_size=s["batch"], min_size=s["imgsz"], max_size=s["imgsz"],
             pretrained=s["pretrained"], amp=False, warmup_iters=min(f.get("warmup_iters", 0), 10),
             model_kwargs={**f.get("model_kwargs", {}), **s.get("faster_rcnn_model_kwargs", {})})
    det["device"] = s.get("device", "cpu")
    return det


def class_names(cfg: Mapping) -> dict[int, str]:
    return {int(k): v for k, v in cfg["detection_classes"].items()}


def prepare_ultralytics(offline: bool) -> None:
    """Disable Ultralytics usage analytics for this process only (the user's
    global Ultralytics settings file is not modified). ``offline`` additionally
    stops any network access, e.g. for smoke tests."""
    if offline:
        os.environ["YOLO_OFFLINE"] = "1"
    try:
        from ultralytics.utils.events import events

        events.enabled = False
    except ImportError:  # older/newer layouts
        pass


def ultralytics_device(device: str) -> str | int:
    """torch-style device string -> Ultralytics ``device`` argument."""
    if device.startswith("cuda"):
        return int(device.split(":")[1]) if ":" in device else 0
    return device


# ---------------------------------------------------------------------------
# Faster R-CNN
# ---------------------------------------------------------------------------
def build_faster_rcnn(arch: str, num_classes: int, pretrained: bool, min_size: int, max_size: int,
                      model_kwargs: Mapping | None = None) -> torch.nn.Module:
    """torchvision Faster R-CNN with a ``num_classes``-way head (background included).
    ``pretrained`` loads COCO detector weights and replaces only the box predictor.
    ``model_kwargs`` are forwarded to the torchvision builder (RPN / ROI settings)."""
    import torchvision.models.detection as tvd
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    if arch not in FASTER_RCNN_ARCHS:
        raise ValueError(f"Unsupported arch '{arch}'. Choose from {FASTER_RCNN_ARCHS}")
    builder = getattr(tvd, arch)
    kw = {"min_size": min_size, "max_size": max_size, **dict(model_kwargs or {})}
    if pretrained:
        model = builder(weights="DEFAULT", **kw)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    else:
        model = builder(weights=None, weights_backbone=None, num_classes=num_classes, **kw)
    return model


def bgr_to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.0)


class FasterRCNNPredictor:
    name = "Faster R-CNN"

    def __init__(self, checkpoint: Path | None = None, device: str = "cpu", score_threshold: float = 0.001,
                 model: torch.nn.Module | None = None, meta: Mapping | None = None):
        if model is None:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
            meta = ckpt["meta"]
            model = build_faster_rcnn(meta["arch"], meta["num_classes"], False, meta["min_size"], meta["max_size"],
                                      meta.get("model_kwargs"))
            model.load_state_dict(ckpt["state_dict"])
        self.meta = dict(meta or {})
        self.model = model.to(device).eval()
        self.model.roi_heads.score_thresh = score_threshold  # low threshold so mAP sees the full PR curve
        self.model.roi_heads.detections_per_img = 100
        self.device = device

    @torch.inference_mode()
    def __call__(self, img_bgr: np.ndarray) -> list[Detection]:
        out = self.model([bgr_to_tensor(img_bgr).to(self.device)])[0]
        boxes, labels, scores = (out[k].detach().cpu().numpy() for k in ("boxes", "labels", "scores"))
        return [Detection(b.astype(np.float32), int(lbl) - 1, float(s)) for b, lbl, s in zip(boxes, labels, scores) if lbl > 0]

    @property
    def torch_model(self) -> torch.nn.Module:
        return self.model


# ---------------------------------------------------------------------------
# YOLOv8
# ---------------------------------------------------------------------------
class YoloPredictor:
    name = "YOLOv8"

    def __init__(self, weights: Path, device: str = "cpu", imgsz: int = 640, conf: float = 0.001, iou: float = 0.7):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device, self.imgsz, self.conf, self.iou = ultralytics_device(device), imgsz, conf, iou

    def __call__(self, img_bgr: np.ndarray) -> list[Detection]:
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device,
                               max_det=100, verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return []
        xyxy, cls, conf = (t.detach().cpu().numpy() for t in (b.xyxy, b.cls, b.conf))
        return [Detection(x.astype(np.float32), int(c), float(s)) for x, c, s in zip(xyxy, cls, conf)]

    @property
    def torch_model(self) -> torch.nn.Module:
        return self.model.model


def cuda_sync(device: str):
    """Return a synchronisation callable for accurate GPU timing, else None."""
    return torch.cuda.synchronize if device.startswith("cuda") and torch.cuda.is_available() else None
