"""Fine-tune torchvision Faster R-CNN on the same split as YOLOv8.

Reads ``detection_coco/`` (identical images and boxes to ``detection_yolo/``),
selects the epoch with the best val mAP@0.5, saves it to
``checkpoints/faster_rcnn_best.pth`` and evaluates on the held-out test split
with the shared evaluator -> ``reports/metrics/faster_rcnn_metrics.json``.

Architecture (``detection.faster_rcnn.arch``):
``fasterrcnn_mobilenet_v3_large_fpn`` (fast, closest in size to YOLOv8n) or
``fasterrcnn_resnet50_fpn_v2`` (accurate, heavy).

Usage::

    python -m src.detection.train_faster_rcnn --smoke-test   # 1 epoch, CPU, random init, offline
    python -m src.detection.train_faster_rcnn                # full run: COCO-pretrained, GPU + AMP
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.detection.evaluation import evaluate_detector, model_size_report
from src.detection.predictors import (
    FasterRCNNPredictor,
    bgr_to_tensor,
    build_faster_rcnn,
    class_names,
    cuda_sync,
    detection_cfg,
)
from src.utils.config import ProjectPaths, get_paths, load_config
from src.utils.io import get_logger, imread, read_json, write_json
from src.utils.seed import get_device, seed_worker, set_seed

log = get_logger(__name__)


class CocoDetectionDataset(Dataset):
    """COCO split -> (image tensor [0,1] RGB, target dict) for torchvision detectors.
    Labels are COCO category ids (1..K); 0 is background."""

    def __init__(self, coco_json: Path, image_dir: Path, train: bool, hflip_p: float = 0.5):
        coco = read_json(coco_json)
        self.image_dir, self.train, self.hflip_p = Path(image_dir), train, hflip_p
        self.images = coco["images"]
        self.anns: dict[int, list[dict]] = {im["id"]: [] for im in self.images}
        for a in coco["annotations"]:
            self.anns[a["image_id"]].append(a)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        im = self.images[i]
        img = bgr_to_tensor(imread(self.image_dir / im["file_name"]))
        boxes = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                              for a in self.anns[im["id"]]], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([a["category_id"] for a in self.anns[im["id"]]], dtype=torch.int64)
        if self.train and torch.rand(1).item() < self.hflip_p:
            w = img.shape[-1]
            img = img.flip(-1)
            boxes = boxes[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([w, 0, w, 0])
        return img, {"boxes": boxes, "labels": labels, "image_id": torch.tensor(im["id"])}


def collate(batch):
    return tuple(zip(*batch))


def warmup_cosine(total_iters: int, warmup_iters: int):
    def f(it: int) -> float:
        if it < warmup_iters:
            return 0.001 + (1 - 0.001) * it / max(1, warmup_iters)
        progress = (it - warmup_iters) / max(1, total_iters - warmup_iters)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


def train_faster_rcnn(cfg: Mapping, paths: ProjectPaths, smoke_test: bool = False, device: str | None = None) -> dict:
    det = detection_cfg(cfg, smoke_test)
    f = det["faster_rcnn"]
    device = device or det.get("device") or get_device(cfg["project"]["device"])
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    ckpt_dir, metrics_dir, _ = paths.outputs(smoke_test)
    split = det.get("eval_split", "test")
    names = class_names(cfg)
    coco = lambda s: (paths.detection_coco / "annotations" / f"instances_{s}.json", paths.detection_coco / "images" / s)  # noqa: E731

    train_ds = CocoDetectionDataset(*coco("train"), train=True)
    g = torch.Generator()
    g.manual_seed(seed)
    workers = int(cfg["project"].get("num_workers", 0))
    loader = DataLoader(train_ds, batch_size=int(f["batch_size"]), shuffle=True, collate_fn=collate,
                        num_workers=workers, worker_init_fn=seed_worker, generator=g,
                        pin_memory=device.startswith("cuda"))

    meta = {"arch": f["arch"], "num_classes": len(names) + 1, "class_names": [names[k] for k in sorted(names)],
            "min_size": int(f["min_size"]), "max_size": int(f["max_size"]),
            "model_kwargs": dict(f.get("model_kwargs") or {})}
    model = build_faster_rcnn(f["arch"], meta["num_classes"], bool(f["pretrained"]), meta["min_size"], meta["max_size"],
                              meta["model_kwargs"]).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=float(f["lr"]), momentum=float(f["momentum"]), weight_decay=float(f["weight_decay"]))
    epochs = int(f["epochs"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(epochs * len(loader), int(f.get("warmup_iters", 0))))
    use_amp = bool(f.get("amp", True)) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    clip = f.get("grad_clip_norm")

    log.info("Training %s (pretrained=%s) on %d images, device=%s, epochs=%d, batch=%d, amp=%s",
             f["arch"], f["pretrained"], len(train_ds), device, epochs, f["batch_size"], use_amp)
    ckpt = ckpt_dir / "faster_rcnn_best.pth"
    best_map, best_epoch, bad_epochs = -1.0, -1, 0
    history: list[dict] = []
    t_start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        losses, t0 = [], time.perf_counter()
        for imgs, targets in loader:
            imgs = [i.to(device, non_blocking=True) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss_dict = model(imgs, targets)
                loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss {loss_dict} at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, float(clip))
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach()))

        val_metrics, _ = evaluate_detector(
            FasterRCNNPredictor(model=model, meta=meta, device=device), *coco("val"),
            conf_threshold=float(det["conf_threshold"]), iou_threshold=float(det["iou_threshold"]), warmup=0,
        )
        rec = {"epoch": epoch + 1, "train_loss": round(float(np.mean(losses)), 4), "val_map50": val_metrics["map50"],
               "val_map50_95": val_metrics["map50_95"], "lr": opt.param_groups[0]["lr"],
               "epoch_time_s": round(time.perf_counter() - t0, 1)}
        history.append(rec)
        log.info("epoch %d/%d  loss=%.4f  val mAP50=%.4f  mAP50-95=%.4f  (%.0fs)", rec["epoch"], epochs,
                 rec["train_loss"], rec["val_map50"], rec["val_map50_95"], rec["epoch_time_s"])

        if val_metrics["map50"] > best_map:
            best_map, best_epoch, bad_epochs = val_metrics["map50"], epoch + 1, 0
            torch.save({"meta": meta, "state_dict": model.state_dict(), "epoch": epoch + 1, "val_map50": best_map}, ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= int(f.get("patience", epochs)):
                log.info("Early stopping: no val mAP50 improvement for %d epochs", bad_epochs)
                break
    train_time = time.perf_counter() - t_start
    log.info("Best epoch %d (val mAP50=%.4f) -> %s", best_epoch, best_map, ckpt)

    predictor = FasterRCNNPredictor(ckpt, device=device)
    metrics, _ = evaluate_detector(
        predictor, *coco(split),
        conf_threshold=float(det["conf_threshold"]), iou_threshold=float(det["iou_threshold"]),
        warmup=int(det.get("fps_warmup", 5)), sync=cuda_sync(device),
    )
    report = {
        "model": "Faster R-CNN",
        "arch": f["arch"],
        "pretrained": bool(f["pretrained"]),
        "smoke_test": smoke_test,
        "device": device,
        "eval_split": split,
        **metrics,
        **model_size_report(predictor.torch_model, ckpt),
        "checkpoint": ckpt.as_posix(),
        "train": {
            "epochs": epochs,
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_val_map50": best_map,
            "min_size": meta["min_size"],
            "batch": int(f["batch_size"]),
            "amp": use_amp,
            "train_time_s": round(train_time, 1),
            "history": history,
        },
    }
    out = metrics_dir / "faster_rcnn_metrics.json"
    write_json(out, report)
    log.info("Faster R-CNN %s: mAP50=%.4f mAP50-95=%.4f P=%.4f R=%.4f mIoU=%.4f FPS=%.1f -> %s", split,
             report["map50"], report["map50_95"], report["precision"], report["recall"], report["mean_iou"], report["fps"], out)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true", help="1 epoch, tiny batch, CPU, synthetic data")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, smoke_test=args.smoke_test)
    train_faster_rcnn(cfg, get_paths(cfg), smoke_test=args.smoke_test, device=args.device)


if __name__ == "__main__":
    main()
