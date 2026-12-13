"""Fine-tune Ultralytics YOLOv8 to detect and classify Real_Face vs Fake_Face.

Trains on ``detection_yolo/`` (train split, model selection on val), copies
the best weights to ``checkpoints/yolo_best.pt`` and evaluates on the held-out
test split with the shared evaluator, writing ``reports/metrics/yolo_metrics.json``.
Ultralytics' own test-split metrics are stored alongside for reference.

Usage::

    python -m src.detection.train_yolo --smoke-test   # 1 epoch, CPU, random init, offline
    python -m src.detection.train_yolo                # full run: pretrained yolov8n.pt, GPU + AMP

Smoke-test outputs go to ``checkpoints/smoke`` and ``reports/*/smoke`` so they
never overwrite results from a full run.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Mapping

from src.detection.evaluation import evaluate_detector, model_size_report
from src.detection.predictors import YoloPredictor, cuda_sync, detection_cfg, prepare_ultralytics, ultralytics_device
from src.utils.config import ProjectPaths, get_paths, load_config
from src.utils.io import get_logger, write_json
from src.utils.seed import get_device, set_seed

log = get_logger(__name__)


def train_yolo(cfg: Mapping, paths: ProjectPaths, smoke_test: bool = False, device: str | None = None) -> dict:
    det = detection_cfg(cfg, smoke_test)
    y = det["yolo"]
    prepare_ultralytics(offline=smoke_test)
    device = device or det.get("device") or get_device(cfg["project"]["device"])
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=False)

    data_yaml = paths.detection_yolo / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} not found - run the Phase 1 data pipeline first")
    ckpt_dir, metrics_dir, _ = paths.outputs(smoke_test)
    split = det.get("eval_split", "test")

    from ultralytics import YOLO

    # *.yaml -> architecture only (random init); *.pt -> pretrained weights (downloaded on first use)
    model = YOLO(y["model"])
    use_amp = bool(y.get("amp", True)) and device.startswith("cuda")
    run_name = "yolo_smoke" if smoke_test else "yolo"
    log.info("Training %s on %s (device=%s, epochs=%d, imgsz=%d, batch=%d, amp=%s)",
             y["model"], data_yaml, device, y["epochs"], y["imgsz"], y["batch"], use_amp)
    t0 = time.perf_counter()
    model.train(
        data=str(data_yaml),
        epochs=int(y["epochs"]),
        imgsz=int(y["imgsz"]),
        batch=int(y["batch"]),
        device=ultralytics_device(device),
        workers=int(y.get("workers", 0)),
        patience=int(y.get("patience", 50)),
        optimizer=y.get("optimizer", "auto"),
        lr0=float(y.get("lr0", 0.01)),
        weight_decay=float(y.get("weight_decay", 0.0005)),
        amp=use_amp,
        cache=y.get("cache", False),
        pretrained=str(y["model"]).endswith(".pt"),
        seed=seed,
        deterministic=bool(cfg["project"].get("deterministic", True)),
        project=str(paths.runs / "detect"),
        name=run_name,
        exist_ok=True,
        plots=not smoke_test,
        verbose=False,
    )
    train_time = time.perf_counter() - t0

    trainer = model.trainer
    best = Path(trainer.best) if Path(trainer.best).exists() else Path(trainer.last)
    ckpt = ckpt_dir / "yolo_best.pt"
    shutil.copy2(best, ckpt)
    log.info("Best weights -> %s", ckpt)

    # Ultralytics' own metrics on the held-out split (reference only)
    native = YOLO(str(ckpt)).val(
        data=str(data_yaml), split=split, imgsz=int(y["imgsz"]), batch=int(y["batch"]),
        device=ultralytics_device(device), plots=False, verbose=False,
        project=str(paths.runs / "detect"), name=f"{run_name}_val", exist_ok=True,
    )
    native_metrics = {
        "map50": round(float(native.box.map50), 4),
        "map50_95": round(float(native.box.map), 4),
        "precision": round(float(native.box.mp), 4),
        "recall": round(float(native.box.mr), 4),
    }

    # Shared evaluator: identical protocol to Faster R-CNN
    predictor = YoloPredictor(ckpt, device=device, imgsz=int(y["imgsz"]))
    metrics, _ = evaluate_detector(
        predictor,
        paths.detection_coco / "annotations" / f"instances_{split}.json",
        paths.detection_coco / "images" / split,
        conf_threshold=float(det["conf_threshold"]),
        iou_threshold=float(det["iou_threshold"]),
        warmup=int(det.get("fps_warmup", 5)),
        sync=cuda_sync(device),
    )

    report = {
        "model": "YOLOv8",
        "arch": Path(str(y["model"])).stem,
        "pretrained": str(y["model"]).endswith(".pt"),
        "smoke_test": smoke_test,
        "device": device,
        "eval_split": split,
        **metrics,
        **model_size_report(predictor.torch_model, ckpt),
        "checkpoint": ckpt.as_posix(),
        "train": {
            "epochs": int(y["epochs"]),
            "epochs_completed": int(getattr(trainer, "epoch", y["epochs"] - 1)) + 1,
            "imgsz": int(y["imgsz"]),
            "batch": int(y["batch"]),
            "amp": use_amp,
            "train_time_s": round(train_time, 1),
            "best_fitness": None if trainer.best_fitness is None else round(float(trainer.best_fitness), 4),
            "run_dir": Path(trainer.save_dir).as_posix(),
        },
        "ultralytics_native_metrics": native_metrics,
    }
    out = metrics_dir / "yolo_metrics.json"
    write_json(out, report)
    log.info("YOLOv8 %s: mAP50=%.4f mAP50-95=%.4f P=%.4f R=%.4f FPS=%.1f -> %s",
             split, report["map50"], report["map50_95"], report["precision"], report["recall"], report["fps"], out)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true", help="1 epoch, tiny batch, CPU, synthetic data")
    ap.add_argument("--device", default=None, help="override device (cpu, cuda, cuda:1, mps)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, smoke_test=args.smoke_test)
    train_yolo(cfg, get_paths(cfg), smoke_test=args.smoke_test, device=args.device)


if __name__ == "__main__":
    main()
