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
src/detection/             YOLOv8 + Faster R-CNN training (Phase 2)
src/models/                CNN, Bi-LSTM, Bi-GRU, dense heads (Phase 3)
src/training/              training loops, metrics, ablations
src/explainability/        Grad-CAM
src/pipeline/              end-to-end runners (run_data_pipeline.py)
src/utils/                 config, seeding/device, Windows-safe IO
app/                       Streamlit demo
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
