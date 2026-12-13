# Phase 4 — Grad-CAM, unified inference and the Streamlit dashboard

## Commands

```powershell
# one video, end to end (smoke checkpoints)
python -m src.pipeline.inference data/smoke/raw/fake/synthetic_fake_000.mp4 --smoke-test
python -m src.pipeline.inference video.mp4 --detector faster_rcnn --classifier cnn_bigru --no-ela

# Grad-CAM figure for the test videos
python -m src.explainability.gradcam --model cnn_bilstm --smoke-test

# dashboard (run from the project root)
streamlit run app/streamlit_app.py
```

## Grad-CAM (`src/explainability/gradcam.py`)

* **Target layer:** the final convolutional block of the shared backbone.
  For EfficientNet-B0 this is `features[8]` (the 1×1 head conv, 1280 channels);
  for ResNeXt50 it is `layer4`.
* **Explained score:** the video-level logit, negated when the explained class
  is REAL. Gradients therefore pass through the Bi-LSTM / Bi-GRU and attention,
  or through the mean over frame logits.
* **How maps are computed:** every frame gets its own map,
  `CAM_t = ReLU(Σ_c α_{t,c} A_{t,c})` with `α` the spatially averaged
  gradients. Each map is upsampled to 224×224 and scaled per frame.
  `frame_energy` keeps the unscaled mean, so frames can still be ranked
  against each other.
* **Implementation:** a forward hook re-roots the graph at the target layer, so
  maps can be computed even when the backbone is frozen. cuDNN is turned off
  during the backward pass because it refuses RNN backward in eval mode.
* **Overlays:** heatmap opacity follows the CAM value, so regions the model
  ignored keep their original pixels.
* **Facial regions:** crops are square boxes around the face with a fixed
  margin, so a fixed template marks the eyes, nose, mouth, jawline/chin, the
  face boundary (where blending seams sit), cheeks, forehead and background.
  `region_attribution` reports each region's share of the Grad-CAM mass and its
  intensity relative to its area. The template is approximate; it does not use
  facial landmarks.

## Unified inference (`src/pipeline/inference.py`)

```python
from src.pipeline.inference import DeepfakeAnalyzer

analyzer = DeepfakeAnalyzer(smoke_test=False)          # loads checkpoints/ lazily
res = analyzer.analyze("clip.mp4", detector="yolo", classifier="cnn_bilstm",
                       enable_gradcam=True, enable_ela=True)
res.verdict, res.confidence, res.timeline(), res.annotated_video
```

| Step | Detail |
|---|---|
| Sampling | T frames (from the classifier checkpoint), uniform segment centres as in training |
| Faces | detections ≥ `detection.conf_threshold`; one primary face per frame, missed frames interpolated |
| Fallback | if the detector finds no face at all: classical face detector, then a centred crop (reported in `notes`) |
| Crops | `aligned_square_crop` with the training margin and size, JPEG round trip at the training quality |
| Verdict | FAKE if P(fake) ≥ the checkpoint threshold; confidence = probability of the verdict's class; flagged below `inference.low_confidence` |
| Per-frame scores | `influence` (occlusion: logit change when the frame's features are replaced by the mean of the others; positive = towards FAKE), `attention` (RNN models), `frame_fake_prob` (cnn_only), `cam_energy`, `ela_mean`, `top_region` |
| Outputs | `runs/inference/<video>_<detector>_<classifier>_<time>/`: `annotated.webm`, `result.json`, `frames.csv` |

**Annotated video.** Every frame of the source video is re-rendered with:

* the interpolated face box, labelled when it is not a direct detection;
* a verdict badge with the confidence and the model names;
* a side panel showing the Grad-CAM overlay of the nearest sampled frame;
* an influence strip at the bottom with a playhead.

The video is encoded as VP8 WebM so it plays in browsers, with MPEG-4 as a
fallback. Small videos are upscaled to at least 360 px high so the text stays
legible.

## Dashboard (`app/streamlit_app.py`)

* **Sidebar:**
  * which checkpoints to use (trained or smoke-test, whichever exist);
  * face detector (YOLOv8 / Faster R-CNN) and temporal model (CNN / CNN + Bi-LSTM / CNN + Bi-GRU);
  * toggles for Grad-CAM, ELA and the annotated video.
* **Video analysis tab:**
  * input: upload a video, or pick a sample (held-out test videos are listed first and labelled with their split);
  * verdict card and P(fake) gauge with the threshold marked;
  * interactive timeline (influence / attention / per-frame P(fake) / Grad-CAM energy / ELA) with a frame inspector;
  * forensics gallery (face, Grad-CAM and ELA per frame, sorted by time or influence);
  * facial-region chart;
  * the annotated video, with downloads for the video, `frames.csv` and `result.json`.
* **Model Benchmarks tab:** the detector comparison table and charts, the
  ablation table, training curves, ROC curves and confusion matrices, and the
  Grad-CAM and forensics figures, read from `reports/` (or `reports/*/smoke`).

`.streamlit/config.toml` binds the server to `localhost`, turns off Streamlit's
usage statistics and raises the upload limit to 500 MB.

## Smoke-test behaviour

The smoke detectors were trained for one epoch from random weights and find no
face above confidence 0.5. The analyzer therefore uses the classical face
detector and says so in its notes. The smoke classifiers give P(fake) ≈ 0.5,
which the app flags as low confidence and smoke-test only. With trained
checkpoints the same code paths run with the detector's boxes.
