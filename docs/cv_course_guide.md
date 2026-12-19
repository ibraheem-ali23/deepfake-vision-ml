# Computer Vision course — report guide

This guide outlines a report for the Computer Vision course and lists talking points for each section. For
every claim it points to the code that implements it and the file that holds the number or figure. The
numbers are from the Kaggle run on Celeb-DF v2 whose outputs are in `checkpoints/` and `reports/`. Smoke-test
outputs (`reports/*/smoke/`) only show that the code runs; do not report them as results.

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
* Celeb-DF v2: 300 real and 300 fake videos sampled with seed 42 from the 890 real (`Celeb-real`,
  `YouTube-real`) and 5,639 fake (`Celeb-synthesis`) videos available.
* Split into train / val / test as 417 / 94 / 89 videos (202 / 50 / 48 real, 215 / 44 / 41 fake).
* Sources: `data/raw/prepare_manifest.json`, `data/splits.json` → `counts`.

**Split before extraction.** The 70/15/15 train/val/test split is made before any frame is saved
(`src/data/extract_frames.py`).
* Celeb-DF: grouped by target identity (163 groups: 59 identities plus 104 YouTube clips, each its own group).
* DFDC: grouped by source video, so a fake and its original real video stay together.
* This keeps every video, and the real clips of each target identity, out of the other splits.
* **Not covered:** the face swapped into a fake (`id21` in `id2_id21_0000`) is a second person who can be in
  another split. In this run 64 of the 89 test videos involve an identity that also occurs in training. Say so
  in the report: the detectors may have seen a test person's face before, though never the same video.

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

**Talking point — label quality.**
* *Synthetic videos.* The labeller's IoU against known boxes is measured by `run_data_pipeline --smoke-test`
  (`reports/metrics/smoke/phase1_smoke_report.json`). This validates the method only.
* *This run.* Every one of the 1,424 test frames (89 videos × 16) received a face box, so no test video fell
  back to the centred box.
* *Not available locally.* The detection rate and the share of interpolated boxes are in
  `data/faces/manifest.json` (`stats`) on Kaggle; that file is not in the downloaded zip.

**Figure:** a few frames with their labelled boxes, plus a row of 224×224 crops.

### 4. Detectors (1–1½ pages)

| | YOLOv8n | Faster R-CNN (MobileNetV3-Large FPN) |
|---|---|---|
| Type | one-stage, anchor-free, decoupled head | two-stage: RPN proposals → RoIAlign → box head |
| Init | COCO-pretrained `yolov8n.pt` | COCO-pretrained; box predictor replaced by a 3-way head (background, Real_Face, Fake_Face) |
| This run | 20 epochs, batch 32, 640 px, 17 min | 8 epochs (best: epoch 5, val mAP@0.5 0.948), batch 4, 64 min |
| Training | Ultralytics trainer, 640 px, built-in augmentation (mosaic, HSV, flips), AMP | SGD, momentum 0.9, lr 0.01, linear warm-up then cosine decay, grad clip 10, horizontal flips, AMP, early stopping on val mAP@0.5 |
| Code | `src/detection/train_yolo.py` | `src/detection/train_faster_rcnn.py` |

**Talking points:**
* **Why MobileNetV3 for Faster R-CNN.** It is the closest speed class to YOLOv8n, so the comparison is about
  the detection paradigm, not backbone size. `fasterrcnn_resnet50_fpn_v2` is the high-accuracy alternative
  (one line in `configs/config.yaml`).
* **Localisation is solved; the class is not.** Each frame holds one large face, and both detectors box it
  equally well: mean IoU of true positives is 0.933 (YOLOv8) and 0.931 (Faster R-CNN). The whole quality gap is
  in the real/fake class: AP@0.5 for `Fake_Face` is 0.632 for YOLOv8 and 0.978 for Faster R-CNN; for
  `Real_Face` it is 0.861 and 0.958.
* **Why Faster R-CNN classifies better (hypotheses to discuss, not tested here):**
  * its box head classifies RoIAligned FPN features of each proposal;
  * it has about 6× more parameters (18.96 M vs 3.14 M);
  * YOLOv8's mosaic and colour augmentation may wash out the subtle blending and colour cues that separate
    fakes.
* **Detection vs authenticity.** Even the better detector judges single frames. The video-level verdict
  comes from the temporal classifiers.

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
* The mAP@0.5 − mAP@0.5:0.95 gap is 0.083 for YOLOv8 and 0.113 for Faster R-CNN; both produce tight boxes.
* Ultralytics' own validator numbers are stored for reference (`yolo_metrics.json` →
  `ultralytics_native_metrics`) but not compared. In this run it reports mAP@0.5 = 0.898 for YOLOv8, against
  0.747 from the shared evaluator. They use a different interpolation and matching scheme; mixing evaluators
  is a common source of unfair comparisons, and this run shows how large the effect can be.
* FPS was measured on the Kaggle GPU (YOLOv8 104.3 FPS / 9.6 ms, Faster R-CNN 39.0 FPS / 25.7 ms). A laptop
  CPU is much slower; always state the device.

### 6. Image forensics (½ page)

**Error level analysis** is `|I − JPEG(I, q = 90)|`. Regions with a different compression history (a
re-rendered face pasted into the frame) re-compress differently.

**SRM residual** applies a 3×3 high-pass kernel (`square3x3` from the SRM bank) to luminance. It suppresses
content and keeps the noise and resampling traces that blending disturbs.

Code: `src/data/forensics.py`. Outputs: `reports/figures/forensics_ela_srm.png` and
`reports/metrics/forensics_summary.json` (mean ELA and SRM RMS per class).

**Talking points:**
* **Test-set means** (768 real and 656 fake face crops):

  | | Real | Fake | Difference |
  |---|---|---|---|
  | ELA mean | 0.966 | 1.006 | +4 % |
  | SRM residual RMS | 1.032 | 1.366 | +32 % |

  The noise residual separates the classes far more than ELA does. This fits blending and resampling
  disturbing high-frequency noise, while every Celeb-DF video shares a similar compression history.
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

**This run.** `gradcam_*.png` and `gradcam_regions_<model>.json` cover the first four test videos (all fake).
* Every model flags two of them correctly (P(fake) ≈ 0.99) and misses the same two (`id10_id7_0006` and
  `id1_id16_0004`).
* Grad-CAM explains the predicted class, so this gives 6 FAKE and 6 REAL explanations across the three
  models.

Share of activation per region; in brackets, the share divided by the region's area:

| Region (area) | Explaining FAKE | Explaining REAL |
|---|---|---|
| Eyes (7 %) | 9 % (1.3×) | 15 % (2.3×) |
| Nose (3 %) | 2 % (0.9×) | 20 % (7.5×) |
| Mouth (4 %) | 5 % (1.4×) | 22 % (5.6×) |
| Cheeks (6 %) | 2 % (0.4×) | 17 % (2.7×) |
| Forehead (6 %) | 13 % (2.0×) | 3 % (0.4×) |
| Jawline / chin (8 %) | 15 % (1.8×) | 7 % (0.9×) |
| Face boundary (25 %) | 18 % (0.7×) | 5 % (0.2×) |
| Background (41 %) | 35 % (0.9×) | 11 % (0.3×) |

* **What it suggests.** Evidence for *fake* sits at the edge of the face (forehead, jaw, boundary), where a
  face-swap blending mask ends. Evidence for *real* sits in the face interior (nose, mouth, cheeks).
* **The caveat.** A third of the FAKE activation lies on the background. That could be the blending seam
  extending beyond the template's face boundary, or a context shortcut. Check the overlays in
  `gradcam_*.png` before claiming either.
* With four videos this is an illustration, not a statistic.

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

**Table 1** (from `reports/metrics/detector_comparison.md`; test split, 1,424 frames, Kaggle GPU):

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | Mean IoU | FPS | Latency (ms) | Params (M) | Size (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8n | 0.7465 | 0.6638 | 0.7797 | 0.8027 | 0.7910 | 0.9329 | 104.31 | 9.59 | 3.14 | 11.97 |
| Faster R-CNN (MobileNetV3-L FPN) | 0.9680 | 0.8547 | 0.8777 | 0.9326 | 0.9043 | 0.9311 | 38.97 | 25.66 | 18.96 | 72.33 |

At the 0.5 operating point: YOLOv8 has 1,143 TP / 323 FP / 281 FN; Faster R-CNN has 1,328 / 185 / 96.

* **Figures:**
  * `yolo_vs_faster_rcnn.png`;
  * `detector_samples.png` (good cases and class errors);
  * the ELA / SRM panel and the Grad-CAM panel.
* **Discussion:**
  * **Speed vs accuracy.** Faster R-CNN costs 2.7× the latency and 6× the parameters. It buys +0.22 mAP@0.5
    and +0.19 mAP@0.5:0.95, almost entirely through better real/fake classification. For a real-time face
    *locator*, YOLOv8n is enough (same IoU, 104 FPS). For a single-frame real/fake decision, Faster R-CNN is
    clearly better.
  * **Localisation vs classification.** Mean IoU is equal and Fake_Face AP differs by 0.35, so the errors
    are class errors.
  * **Grad-CAM.** FAKE verdicts rest on the face periphery and surroundings (blending boundary); REAL
    verdicts rest on the face interior. Both missed fakes were explained as REAL from the interior: there the
    swap looked consistent, and no boundary artefact outweighed it.

### 10. Limitations and future work
* **Pseudo labels.** Detection ground truth comes from a face detector, so mAP measures agreement with it.
  Manually check a sample of boxes to estimate label noise.
* **Video-level labels.** Every face box inherits the video's real/fake label. Frame-level manipulation masks
  (available in FaceForensics++) would give cleaner supervision.
* **Swapped-in identities.** The split groups target identities only (see section 3), so a test person's
  face may occur in a training fake.
* **Training budget.** One run per detector with a short schedule (20 and 8 epochs), with no repeated seeds,
  so differences of a few hundredths are not meaningful.
* **Generalisation.** Test cross-dataset (train Celeb-DF → test DFDC).
* **Next steps:**
  * landmark-based regions instead of the template;
  * a larger YOLO (s/m) or ResNet-50 Faster R-CNN to trace the speed–accuracy curve.

---

## Likely questions and short answers

* **Why auto-label instead of using dataset annotations?** Celeb-DF and DFDC ship no face boxes.
  Auto-labelling with interpolation and primary-face tracking gives consistent boxes at scale, and the same
  pipeline produces the classifier crops.
* **Couldn't the detector cheat by memorising faces?**
  * *What the split guarantees.* No video crosses splits, and no target identity does. A test
    (`tests/test_pipeline.py`) checks that frames, crops, YOLO and COCO images follow the split.
  * *What it doesn't.* A swapped-in face can still appear in both training and test, so some memorisation of
    identities cannot be ruled out.
  * *Why it wasn't fixed.* A stricter per-face split is not possible on this sample: linked identities form
    only 8 groups, and one holds 307 of the 496 Celeb-DF videos.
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
