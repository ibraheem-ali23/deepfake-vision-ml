# Computer Vision course — report guide

This guide outlines a report for the Computer Vision course and lists talking points for each section. For
every claim it points to the code that implements it and the file that holds the number or figure. The
numbers themselves come from your own run (the GPU notebook or local training); none are filled in here.
Smoke-test outputs (`reports/*/smoke/`) only show that the code runs; do not report them as results.

**Scope for this course:** turning raw video into labelled detection data, comparing a one-stage and a
two-stage detector, image forensics (ELA, SRM) and visual explanation (Grad-CAM). The temporal classifiers
belong to the ML course; here they appear only as the model that Grad-CAM explains.

---

## Suggested report structure

### 1. Introduction (½ page)
* **Problem.** Face-swap videos (Celeb-DF, DFDC) look real frame by frame. Detecting them starts with finding
  the face reliably and ends with showing *why* a clip is flagged.
* **Contributions:**
  1. an automatic face-labelling pipeline that turns videos into YOLO and COCO datasets;
  2. a controlled YOLOv8 vs Faster R-CNN comparison under one evaluator;
  3. ELA and SRM forensic views;
  4. Grad-CAM explanations with facial-region attribution, in an interactive demo.

### 2. Related work (½–1 page)

| Topic | Reference |
|---|---|
| Two-stage detection | Ren et al., *Faster R-CNN*, NeurIPS 2015; Lin et al., *Feature Pyramid Networks*, CVPR 2017 |
| One-stage detection | Redmon et al., *YOLO*, CVPR 2016; Jocher et al., *Ultralytics YOLOv8*, 2023 (anchor-free, decoupled head) |
| Light backbones | Howard et al., *MobileNetV3*, ICCV 2019 |
| Face detection | Viola & Jones, CVPR 2001 (Haar); Wu et al., *YuNet*, 2023 |
| Forensics | Krawetz, *A Picture's Worth* (ELA), 2007; Fridrich & Kodovský, *Rich Models for Steganalysis*, 2012 (SRM) |
| Explainability | Selvaraju et al., *Grad-CAM*, ICCV 2017 |
| Datasets | Li et al., *Celeb-DF*, CVPR 2020; Dolhansky et al., *DFDC*, 2020; Rössler et al., *FaceForensics++*, ICCV 2019 |

### 3. Data and preprocessing (1 page)

**Dataset and sampling.**
* State the dataset and how many videos per class you used (`MAX_VIDEOS_PER_CLASS`, balanced).
* Source: `data/raw/prepare_manifest.json`, `data/splits.json` → `counts`.

**Split before extraction.** The 70/15/15 train/val/test split is made before any frame is saved
(`src/data/extract_frames.py`).
* Celeb-DF: grouped by target identity.
* DFDC: grouped by source video, so a fake and its original real video stay together.
* This keeps a face seen in training out of the test images.

**Frame sampling.** 16 frames per video at segment centres, `floor((k + 0.5) · N / 16)`.
* This covers the whole clip evenly.
* It is deterministic, so YOLO, Faster R-CNN and the classifiers all see the same frames.

**Automatic face labelling** (`src/data/face_detector.py`, `src/data/auto_labeler.py`):
* Detector chain YuNet → SSD → Haar, using the first one available.
* *Primary-face tracking:*
  * the median box over the video is the reference;
  * each frame keeps the face that best overlaps the reference, weighted by score × area;
  * this rejects spurious detections and background faces.
* Missed frames are filled by linear interpolation from neighbouring detections. If a video has no detection
  at all, a centred box is used, and these boxes are left out of the detection labels by default.
* *Crops:* one affine warp to a square, 224×224, with 30 % margin and the eyes levelled when YuNet supplies
  landmarks.

**Export.** The same boxes are written as YOLO txt and as COCO JSON (`category_id = class + 1`, since
torchvision reserves 0 for background). Class names are `Real_Face` / `Fake_Face`; each box inherits its
video's label.

**Talking point — label quality.** On synthetic videos with known boxes, the labeller's IoU against ground
truth is measured by `run_data_pipeline --smoke-test` (`reports/metrics/smoke/phase1_smoke_report.json`). This
validates the method only. On real data, report the detection rate from `data/faces/manifest.json` (`stats`)
and the share of interpolated boxes.

**Figure:** a few frames with their labelled boxes, plus a row of 224×224 crops.

### 4. Detectors (1–1½ pages)

| | YOLOv8n | Faster R-CNN (MobileNetV3-Large FPN) |
|---|---|---|
| Type | one-stage, anchor-free, decoupled head | two-stage: RPN proposals → RoIAlign → box head |
| Init | COCO-pretrained `yolov8n.pt` | COCO-pretrained; box predictor replaced by a 3-way head (background, Real_Face, Fake_Face) |
| Training | Ultralytics trainer, 640 px, built-in augmentation (mosaic, HSV, flips), AMP | SGD, momentum 0.9, lr 0.01, linear warm-up then cosine decay, grad clip 10, horizontal flips, AMP, early stopping on val mAP@0.5 |
| Code | `src/detection/train_yolo.py` | `src/detection/train_faster_rcnn.py` |

**Talking points:**
* **Why MobileNetV3 for Faster R-CNN.** It is the closest speed class to YOLOv8n, so the comparison is about
  the detection paradigm, not backbone size. `fasterrcnn_resnet50_fpn_v2` is the high-accuracy alternative
  (one line in `configs/config.yaml`).
* **Single-face frames favour one-stage detectors.** Most frames contain one large face. RPN proposals add
  cost without much benefit, while a dense one-stage head handles a large centred object easily.
* **Detection vs authenticity.** Classifying `Fake_Face` from a single frame is much harder than localising a
  face. Expect a high localisation IoU, with most errors coming from the real/fake class confusion. This is
  what motivates the temporal classifiers.

### 5. Evaluation protocol (½ page)

One evaluator is used for both models (`src/detection/evaluation.py`); each model is wrapped as an image →
(box, class, score) function. Results go to `reports/metrics/detector_comparison.csv` / `.md`.

| Metric | Definition here |
|---|---|
| mAP@0.5, mAP@0.5:0.95 | pycocotools `COCOeval`, class-aware, predictions kept down to score 0.001 (full PR curve) |
| Precision / Recall / F1 | at confidence 0.5. Greedy one-to-one matching by score; a TP needs the same class and IoU ≥ 0.5. A box with the wrong class counts as a false positive. |
| Mean IoU | average IoU of the true-positive matches (localisation quality, independent of class errors) |
| FPS / latency | end to end (pre-processing + forward + NMS), batch 1, 5 untimed warm-up images, CUDA-synchronised; same device for both models |
| Size | parameters × 4 bytes (fp32), plus on-disk checkpoint size |

**Talking points:**
* mAP@0.5:0.95 rewards tight boxes. The gap between mAP@0.5 and mAP@0.5:0.95 shows localisation precision.
* Ultralytics' own validator numbers are stored for reference (`yolo_metrics.json` →
  `ultralytics_native_metrics`) but not compared. They use a different interpolation and matching scheme, and
  mixing evaluators is a common source of unfair comparisons.
* FPS measured on a Kaggle T4 differs from a laptop. Always state the device.

### 6. Image forensics (½ page)

**Error level analysis** is `|I − JPEG(I, q = 90)|`. Regions with a different compression history (a
re-rendered face pasted into the frame) re-compress differently.

**SRM residual** applies a 3×3 high-pass kernel (`square3x3` from the SRM bank) to luminance. It suppresses
content and keeps the noise and resampling traces that blending disturbs.

Code: `src/data/forensics.py`. Outputs: `reports/figures/forensics_ela_srm.png` and
`reports/metrics/forensics_summary.json` (mean ELA and SRM RMS per class).

**Talking points:**
* ELA is sensitive to the *whole* compression chain. Videos are re-encoded on upload, which weakens it; that
  is why training uses mild JPEG and blur augmentation.
* Report the per-class means as descriptive statistics, not as a classifier.

### 7. Explainability: Grad-CAM (1 page)

**Where it attaches.** Grad-CAM targets the final convolutional block of the backbone: EfficientNet-B0
`features[8]` (1×1 conv, 1280 channels); for ResNeXt50, `layer4`.

**What it explains.** The *video-level* logit, negated for a REAL verdict. Gradients pass through the
Bi-LSTM / Bi-GRU and attention, so each of the 16 frames gets a map, and frames the temporal model relies on
carry more energy (`frame_energy`). Code: `src/explainability/gradcam.py`.

**How maps are computed:**
* `CAM_t = ReLU(Σ_c α_{t,c} A_{t,c})`;
* upsampled to 224×224 and scaled to [0, 1] per frame;
* overlay opacity follows the CAM value, so regions the model ignored keep their original pixels.

**Facial-region attribution.** The crops are square boxes with a fixed margin, so a template splits each crop
into eyes, nose, mouth, jawline / chin, face boundary, cheeks, forehead and background. Report each region's
share of activation, and its share relative to its area. The JSON for the test videos is
`reports/metrics/gradcam_regions_<model>.json`.

**Talking points:**
* **Limitation.** The template is approximate, not landmark-based; present the regions as coarse.
* **Sanity checks worth showing:**
  * the maps change when the explained class flips from FAKE to REAL (covered by a test);
  * a model that attends mostly to the *background* is a red flag for shortcut learning (e.g. compression
    differences between real and fake sources).

**Figures:** `reports/figures/gradcam_cnn_bilstm.png` (face crops above, overlays below, per test video) and a
dashboard screenshot.

### 8. System demo (½ page)

`DeepfakeAnalyzer` (`src/pipeline/inference.py`) runs the full chain on any video:

* **Steps:** sample → detect → crop (same geometry as training) → classify → Grad-CAM + ELA.
* **Face-detection fallback:** if the chosen detector finds no face, it uses the classical face detector and
  says so in the result's notes.
* **Outputs:** an annotated WebM with the box, a verdict badge, a Grad-CAM side panel and an influence
  timeline.

The Streamlit dashboard (`app/streamlit_app.py`) has the analysis view and a Model Benchmarks tab.

### 9. Results and discussion (1–1½ pages)

* **Table 1:** detector comparison (`detector_comparison.md`). **Figure:** `yolo_vs_faster_rcnn.png`.
* **Figure:** sample test predictions (`detector_samples.png`): good cases, missed faces, class errors.
* **Figure:** ELA / SRM panel; Grad-CAM panel.
* **Discussion prompts:**
  * Speed–accuracy trade-off: is Faster R-CNN's extra latency paid back in mAP@0.5:0.95?
  * Is most of the error localisation or classification? Compare mean IoU of TPs with precision.
  * Do Grad-CAM maps concentrate on the face interior or the boundary for correctly flagged fakes?

### 10. Limitations and future work
* **Pseudo labels.** Detection ground truth comes from a face detector, so mAP measures agreement with it.
  Manually check a sample of boxes to estimate label noise.
* **Video-level labels.** Every face box inherits the video's real/fake label. Frame-level manipulation masks
  (available in FaceForensics++) would give cleaner supervision.
* **Generalisation.** Test cross-dataset (train Celeb-DF → test DFDC).
* **Next steps:**
  * landmark-based regions instead of the template;
  * a larger YOLO (s/m) or ResNet-50 Faster R-CNN to trace the speed–accuracy curve.

---

## Likely questions and short answers

* **Why auto-label instead of using dataset annotations?** Celeb-DF and DFDC ship no face boxes.
  Auto-labelling with interpolation and primary-face tracking gives consistent boxes at scale, and the same
  pipeline produces the classifier crops.
* **Couldn't the detector cheat by memorising faces?** Splits are grouped by identity / source video before
  extraction, and a test (`tests/test_pipeline.py`) checks that frames, crops, YOLO and COCO images never
  cross splits.
* **Why is class-aware matching strict?** A correct box with the wrong real/fake label is a wrong answer for
  this task, so it counts as a false positive. Mean IoU still reports localisation separately.
* **Why per-frame normalised Grad-CAM?** It shows *where* the model looked in each frame. `frame_energy` keeps
  the unnormalised strength, so *when* is preserved too.

## Reproduce the figures

```powershell
python -m src.detection.compare_detectors
python -m src.data.forensics
python -m src.explainability.gradcam --model cnn_bilstm
streamlit run app/streamlit_app.py
```
