# Spatiotemporal Deepfake Video Detection

This project detects face-swap deepfakes in video. It locates the face in each sampled frame, then decides
whether the clip is real or fake from how the face looks *and* how it changes over time. Every decision comes
with visual evidence: Grad-CAM heatmaps, error level analysis and per-frame scores.

It was built for two university courses, and each part maps onto one of them:

| Computer Vision | Advanced Machine Learning |
|---|---|
| Automatic face labelling of video frames | CNN vs CNN + Bi-LSTM vs CNN + Bi-GRU ablation |
| YOLOv8 vs Faster R-CNN face detection (mAP, IoU, FPS) | Temporal attention, regularisation, early stopping |
| Error level analysis and SRM noise residuals | Leakage-free splits, ROC-AUC / F1 with bootstrap CIs |
| Grad-CAM on the CNN backbone | Reproducible configuration, seeds and tests |

Course write-up guides: [docs/cv_course_guide.md](docs/cv_course_guide.md) and
[docs/ml_course_guide.md](docs/ml_course_guide.md).

## How it works

```
video ──► 16 frames (uniform) ──► face detector ──► 224×224 face crops ──► CNN per frame ──► temporal model ──► P(fake)
            (split decided            YOLOv8 /          aligned, same          EfficientNet-B0     mean | Bi-LSTM |
             per video first)         Faster R-CNN      geometry as training   (shared)            Bi-GRU + attention
                                                                                    │
                                                         Grad-CAM, ELA, per-frame influence ◄──┘
```

1. **Data.** Videos are split into train / validation / test *before* any frame is extracted. Splits are made
   per video, or per identity / source video for Celeb-DF and DFDC, so the same face never appears in two
   splits. Sixteen frames are sampled per video. A classical face detector labels them, which produces face
   crops plus YOLO and COCO detection datasets from the same split.
2. **Detection.** YOLOv8n and Faster R-CNN (MobileNetV3-FPN) are trained on those labels to find
   `Real_Face` / `Fake_Face` boxes. One shared evaluator scores both.
3. **Classification.** Three video classifiers share the same backbone, head and training recipe. Only the
   temporal part differs: averaging frame scores, a Bi-LSTM, or a Bi-GRU with attention.
4. **Explanation and demo.** `DeepfakeAnalyzer` runs the whole chain on any video. The Streamlit dashboard
   shows the verdict, a frame timeline, Grad-CAM and ELA views, an annotated video and the benchmark results.

## Repository layout

```
configs/config.yaml          every path, seed and hyper-parameter in one place
src/data/                    splitting, frame extraction, face labelling, datasets, forensics,
                             Celeb-DF / DFDC preparation, synthetic test videos
src/detection/               YOLOv8 and Faster R-CNN training, shared evaluator, comparison report
src/models/architectures.py  cnn_only, cnn_bilstm, cnn_bigru
src/training/                classifier training, metrics, ablation evaluation
src/explainability/          Grad-CAM with facial-region attribution
src/pipeline/                data pipeline runner and DeepfakeAnalyzer (end-to-end inference)
app/streamlit_app.py         dashboard
notebooks/train_on_gpu.ipynb full training run on Kaggle or Colab
tests/                       pytest suite (runs on CPU in about two minutes)
docs/                        per-phase notes and the two course guides
```

## Setup on Windows

Python 3.10 or newer. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

* **Execution policy error.** If `Activate.ps1` is blocked, run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
* **NVIDIA GPU.** Install the CUDA build of torch instead, e.g.
  `--index-url https://download.pytorch.org/whl/cu124`.
* **OpenCV version.** It is pinned below 5: OpenCV 5 no longer ships the Haar face detector used as the last
  fallback.
* **Better face labels (optional).** `python -m src.data.face_detector --download` fetches the YuNet and SSD
  face detectors. Without them the built-in Haar cascade is used.

## Quick smoke test (CPU, about 10 minutes)

The smoke test generates 12 synthetic cartoon-face videos and runs every stage on them for one or two epochs.
Its outputs go to `data/smoke/`, `checkpoints/smoke/` and `reports/*/smoke/`, so they never mix with real
results.

```powershell
python -m src.pipeline.run_data_pipeline --smoke-test
python -m src.detection.train_yolo --smoke-test
python -m src.detection.train_faster_rcnn --smoke-test
python -m src.detection.compare_detectors --smoke-test
python -m src.training.train_classifier --model cnn_only --smoke-test
python -m src.training.train_classifier --model cnn_bilstm --smoke-test
python -m src.training.train_classifier --model cnn_bigru --smoke-test
python -m src.training.evaluate_ablation --smoke-test
python -m src.pipeline.inference data/smoke/raw/fake/synthetic_fake_000.mp4 --smoke-test
```

Smoke models are trained from random weights on toy data. They show that the code works, not how well it
detects deepfakes.

## Training on real data

Use [notebooks/train_on_gpu.ipynb](notebooks/train_on_gpu.ipynb) on a free Kaggle or Colab GPU:

1. Attach Celeb-DF v2 or DFDC.
2. Set `MAX_VIDEOS_PER_CLASS` (300 per class is planned to fit in about 1–1.5 hours on a T4).
3. Run all cells.
4. Download `deepfake_results.zip` and unzip it into this folder:

```powershell
Expand-Archive -Path $HOME\Downloads\deepfake_results.zip -DestinationPath . -Force
```

To train locally instead, put videos in `data/raw/real/` and `data/raw/fake/`, or prepare a public dataset:

```powershell
python -m src.data.prepare_dataset --dataset celebdf --src D:\datasets\Celeb-DF-v2 --max-per-class 300 --mode copy
```

Then set `data.split.group_regex: "^(.+?)__"` in `configs/config.yaml` and run the commands above without
`--smoke-test`.

## Dashboard

```powershell
streamlit run app/streamlit_app.py
```

The dashboard opens at http://localhost:8501.

* **Sidebar.** Pick the face detector (YOLOv8 or Faster R-CNN), the temporal model and the views. It uses
  trained checkpoints when `checkpoints/` contains them; otherwise it falls back to the smoke-test models.
* **Video analysis tab.** Upload a video or pick a sample to get the verdict and confidence, a per-frame
  timeline, Grad-CAM and ELA views, and a downloadable annotated video.
* **Model Benchmarks tab.** Shows the detector comparison and the ablation results from `reports/`.

## Tests

```powershell
python -m pytest -q
```

The suite builds a small synthetic project in a temporary folder. It checks:

* split and leakage rules, frame sampling and face labelling;
* the detection evaluator;
* model shapes, partial fine-tuning, augmentation consistency and metrics;
* Grad-CAM;
* end-to-end inference;
* that the dashboard starts.

## Documentation

| Topic | File |
|---|---|
| Data pipeline, split and output formats | [docs/phase1_data_pipeline.md](docs/phase1_data_pipeline.md) |
| YOLOv8 vs Faster R-CNN, ELA / SRM | [docs/phase2_detection.md](docs/phase2_detection.md) |
| Temporal ablation and training recipe | [docs/phase3_temporal_ablation.md](docs/phase3_temporal_ablation.md) |
| Grad-CAM, inference pipeline, dashboard | [docs/phase4_explainability_demo.md](docs/phase4_explainability_demo.md) |
| Computer Vision course report guide | [docs/cv_course_guide.md](docs/cv_course_guide.md) |
| Advanced ML course report guide | [docs/ml_course_guide.md](docs/ml_course_guide.md) |

## Limitations

* **Face labels are automatic.** Detector "ground truth" comes from a classical face detector, not human
  annotation, so detection mAP measures agreement with that labeller.
* **Real/fake labels are per video.** Every face box inherits the video's label. A detector therefore learns
  the real/fake distinction only indirectly; the temporal classifiers do the actual verdict.
* **Generalisation is not guaranteed.** Results on one dataset (e.g. Celeb-DF) do not carry over to other
  manipulation methods without cross-dataset testing.
* **Facial regions are approximate.** The Grad-CAM regions come from a fixed template of the aligned crop,
  not from landmarks.
