# Spatiotemporal Deepfake Video Detection

Dual-purpose academic project:

* **Computer Vision** — face detection/auto-labelling, YOLOv8 vs. Faster R-CNN
  (Real_Face / Fake_Face), preprocessing, Grad-CAM.
* **Advanced Machine Learning** — CNN, CNN + Bi-LSTM, CNN + Bi-GRU, dense heads,
  ablation study, regularisation, rigorous metrics.

## Layout

```
configs/config.yaml        single source of truth: paths, seeds, device, hyper-parameters
src/data/                  Phase 1: split, frame extraction, auto-labelling, datasets
  generate_dummy_data.py   synthetic real/fake clips for CPU smoke tests
  extract_frames.py        video-level stratified split -> splits.json, N=16 uniform frames
  face_detector.py         YuNet -> SSD -> Haar fallback chain
  auto_labeler.py          224x224 face sequences + YOLO + COCO annotations
  transforms.py            temporally consistent augmentations (torchvision v2)
  dataset.py               FaceSequenceDataset (sequence / frame mode) + DataLoaders
  forensics.py             Error Level Analysis + SRM high-pass residuals
src/detection/             YOLOv8 + Faster R-CNN training, shared evaluator, comparison
src/models/architectures.py  cnn_only / cnn_bilstm / cnn_bigru on a shared backbone
src/training/              classifier training, metrics, ablation evaluation
src/explainability/        Grad-CAM on the final conv block, facial-region attribution
src/pipeline/              data pipeline runner, unified DeepfakeAnalyzer (inference.py)
src/utils/                 config, seeding/device, Windows-safe IO
app/streamlit_app.py       Streamlit dashboard
notebooks/  docs/  tests/  reports/{figures,metrics}/
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional: cache the stronger face detectors (otherwise the bundled Haar cascade is used):

```powershell
python -m src.data.face_detector --download
```

## Phase 1 — data pipeline

Smoke test on synthetic data (CPU, ~1 minute, writes only under `data/smoke/`):

```powershell
python -m src.pipeline.run_data_pipeline --smoke-test
```

Real data: put videos in `data/raw/real/` and `data/raw/fake/` (sub-folders allowed), then

```powershell
python -m src.pipeline.run_data_pipeline
```

or step by step: `python -m src.data.extract_frames` then `python -m src.data.auto_labeler`.

Tests: `python -m pytest -q`

### Leakage controls

* The split is made per **video** (or per identity group via `data.split.group_regex`,
  e.g. `^(\d{3})` for FaceForensics++) **before** any frame is extracted.
* `splits.json` is reused on every later run; if the videos on disk change, the
  pipeline stops instead of silently reshuffling (`--force-split` to rebuild).
* Face crops, YOLO and COCO datasets are all derived from that one split, so
  every model is evaluated on exactly the same held-out videos.

See [docs/phase1_data_pipeline.md](docs/phase1_data_pipeline.md) for output formats.

## Phase 2 — YOLOv8 vs Faster R-CNN, image forensics

```powershell
python -m src.detection.train_yolo --smoke-test
python -m src.detection.train_faster_rcnn --smoke-test
python -m src.detection.compare_detectors --smoke-test
python -m src.data.forensics --smoke-test
```

Drop `--smoke-test` for full GPU training (COCO-pretrained weights, AMP). Both
detectors are scored by one shared evaluator on the same test split; results go
to `reports/metrics/` and `reports/figures/`, weights to `checkpoints/`.
Details: [docs/phase2_detection.md](docs/phase2_detection.md).

## Phase 3 — Temporal ablation: CNN vs CNN + Bi-LSTM vs CNN + Bi-GRU

```powershell
python -m src.training.train_classifier --model cnn_only --smoke-test
python -m src.training.train_classifier --model cnn_bilstm --smoke-test
python -m src.training.train_classifier --model cnn_bigru --smoke-test
python -m src.training.evaluate_ablation --smoke-test
```

The three models share the backbone (EfficientNet-B0 or ResNeXt50, partial
fine-tuning), the MLP head and the training recipe; only the temporal module
differs. The evaluation writes the ablation table, training curves, confusion
matrices and a combined ROC plot.
Details: [docs/phase3_temporal_ablation.md](docs/phase3_temporal_ablation.md).

## Phase 4 — Grad-CAM, unified inference and the Streamlit dashboard

```powershell
python -m src.pipeline.inference data/smoke/raw/fake/synthetic_fake_000.mp4 --smoke-test
python -m src.explainability.gradcam --model cnn_bilstm --smoke-test
streamlit run app/streamlit_app.py
```

`DeepfakeAnalyzer` (`src/pipeline/inference.py`) takes a video path and runs
frame sampling, face detection (YOLOv8 or Faster R-CNN), the temporal
classifier, Grad-CAM and ELA. It returns the verdict with its confidence,
per-frame scores, and an annotated video with the face box, a verdict badge and
a Grad-CAM side panel. The dashboard wraps it and adds a "Model Benchmarks" tab
with the detector comparison and ablation results from `reports/`.
Details: [docs/phase4_explainability_demo.md](docs/phase4_explainability_demo.md).
