# Phase 2 — Face detection & classification: YOLOv8 vs Faster R-CNN, image forensics

## Task

Both detectors localise the face in a sampled frame **and** classify it as
`Real_Face` (0) or `Fake_Face` (1). They train on the train split, select a model
on val and are scored on the held-out test split produced in Phase 1 — the same
videos, frames and boxes for both (`detection_yolo/` and `detection_coco/` hold
identical images).

## Commands

```powershell
python -m src.detection.train_yolo --smoke-test          # CPU, 1 epoch, random init, offline
python -m src.detection.train_faster_rcnn --smoke-test
python -m src.detection.compare_detectors --smoke-test
python -m src.data.forensics --smoke-test                # ELA / SRM figure

# full runs (GPU + AMP, COCO-pretrained weights downloaded on first use)
python -m src.detection.train_yolo
python -m src.detection.train_faster_rcnn
python -m src.detection.compare_detectors
```

Smoke runs write to `checkpoints/smoke/`, `reports/metrics/smoke/` and
`reports/figures/smoke/` so they never overwrite a full run.

## Outputs

| File | Content |
|---|---|
| `checkpoints/yolo_best.pt` | best YOLOv8 weights (val fitness) |
| `checkpoints/faster_rcnn_best.pth` | `{"meta", "state_dict", "epoch", "val_map50"}` — best val mAP@0.5 |
| `reports/metrics/yolo_metrics.json` | test metrics + training summary + Ultralytics' own metrics for reference |
| `reports/metrics/faster_rcnn_metrics.json` | test metrics + per-epoch history |
| `reports/metrics/detector_comparison.{csv,md}` | side-by-side table |
| `reports/figures/yolo_vs_faster_rcnn.png` | quality / FPS / size bar charts |
| `reports/figures/detector_samples.png`, `detector_samples/*.jpg` | GT (dashed) + predictions with class and score |
| `reports/figures/forensics_ela_srm.png`, `reports/metrics/forensics_summary.json` | ELA / SRM views and per-class energies |

## Evaluation protocol (identical for both models)

Implemented once in `src/detection/evaluation.py`; each model is wrapped as a
predictor returning `(box, class, score)` for a BGR image.

* **mAP@0.5, mAP@0.5:0.95** — pycocotools `COCOeval` on predictions kept down to
  score 0.001 (full precision–recall curve), class-aware.
* **Precision, Recall, F1, Mean IoU** — at the operating point
  `detection.conf_threshold` (0.5): predictions sorted by score, greedily matched
  one-to-one to an unmatched ground-truth box of the same class with IoU ≥ 0.5.
  Mean IoU averages the true-positive matches (localisation quality).
* **FPS** — images per second for the full call (pre-processing, forward, NMS),
  batch 1, after `fps_warmup` untimed images, with CUDA synchronisation on GPU.
  Both models must be timed on the same device for the numbers to be comparable.
* **Model size** — parameters × 4 bytes (fp32), so YOLO's half-precision
  checkpoints and torchvision's fp32 state dicts are compared fairly; the on-disk
  checkpoint size is listed too.

Ultralytics' built-in validator numbers are stored under
`ultralytics_native_metrics` in `yolo_metrics.json` for reference only; they use
a different matching/interpolation scheme and are not used in the comparison.

## Model choices

* **YOLOv8n** — one-stage, anchor-free, ~3.0 M parameters.
* **Faster R-CNN, MobileNetV3-Large FPN** (default) — two-stage; the lightest
  torchvision variant and the fairest speed comparison with YOLOv8n. Switch to
  `fasterrcnn_resnet50_fpn_v2` in `config.yaml` for the high-accuracy baseline.
  With pretrained weights the COCO box predictor is replaced by a 3-way head
  (background, Real_Face, Fake_Face).
* Faster R-CNN training: SGD (momentum 0.9), linear warm-up + cosine decay,
  gradient clipping, horizontal-flip augmentation, AMP on CUDA, early stopping on
  val mAP@0.5.

## Image forensics (`src/data/forensics.py`)

* **Error Level Analysis** — |image − JPEG(image, q=90)|. Regions with a different
  compression history (re-rendered or pasted faces) re-compress differently.
* **SRM residual** — 3×3 high-pass kernel from the Spatial Rich Model bank
  (`square3x3`, also `second_order`, `first_order`) applied to luminance; removes
  content and keeps the noise / resampling traces that blending disturbs.

These are visualisations and optional preprocessing; the stored crops are not modified.

## Notes on the smoke test

Smoke runs start from random weights (`yolov8n.yaml`, `weights=None`) so they need
no downloads and finish on a laptop CPU; after one epoch mAP is ≈ 0 by design —
the run verifies the training → checkpoint → evaluation → comparison path, not
accuracy. The Faster R-CNN smoke run also uses fewer RPN proposals
(`detection.smoke.faster_rcnn_model_kwargs`); full runs keep torchvision defaults.
