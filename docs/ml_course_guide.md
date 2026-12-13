# Advanced Machine Learning course — report guide

This guide outlines a report for the Advanced ML course and lists talking points for each section. Every
design choice links to the code, and every number comes from a file your run writes. Nothing is filled in here
because results depend on your training run. Smoke-test outputs (`reports/*/smoke/`, 2 epochs on 12 synthetic
videos) only show that the pipeline runs; do not report them as findings.

**Research question:** *Does modelling the order of frames improve video-level deepfake detection over a
per-frame CNN, and does the choice of recurrent unit (LSTM vs GRU) matter?*

---

## Suggested report structure

### 1. Introduction (½ page)
* Deepfakes leave spatial artefacts (blending, texture) and temporal ones (flicker, inconsistent motion
  between frames). A per-frame CNN sees only the first kind.
* **Hypothesis H1:** a recurrent model over frame features improves ROC-AUC over averaging frame scores.
* **Hypothesis H2:** a Bi-GRU matches a Bi-LSTM with fewer parameters.
* **Contributions:**
  1. a controlled three-way ablation;
  2. a leakage-free evaluation protocol;
  3. uncertainty estimates for every headline metric.

### 2. Related work (½ page)

| Topic | Reference |
|---|---|
| Backbones | Tan & Le, *EfficientNet*, ICML 2019; Xie et al., *ResNeXt*, CVPR 2017 |
| Recurrent units | Hochreiter & Schmidhuber, *LSTM*, 1997; Cho et al., *GRU*, 2014; Schuster & Paliwal, *Bidirectional RNNs*, 1997 |
| Attention pooling | Bahdanau et al., *Neural Machine Translation by Jointly Learning to Align and Translate*, ICLR 2015 |
| CNN + RNN deepfake detection | Güera & Delp, AVSS 2018; Sabir et al., CVPR-W 2019 |
| Optimisation | Loshchilov & Hutter, *AdamW*, ICLR 2019; *SGDR / cosine annealing*, ICLR 2017; Ba et al., *Layer Normalization*, 2016 |
| Evaluation | Efron & Tibshirani, *An Introduction to the Bootstrap*, 1993 |
| Datasets | Li et al., *Celeb-DF*, CVPR 2020; Dolhansky et al., *DFDC*, 2020 |

### 3. Problem formulation and data (½–1 page)
* **Input.** A clip `x ∈ R^{T×3×224×224}` (T = 16 face crops, ImageNet-normalised).
* **Output.** `P(fake)`; decision threshold 0.5, fixed in advance and never tuned on test.
* **Loss.** `BCEWithLogitsLoss` with `pos_weight = #real / #fake`, computed from the train split
  (`src/training/train_classifier.py`). This handles residual class imbalance without resampling.
* **Data.** Report the dataset, the number of videos per class and the per-split counts
  (`data/splits.json` → `counts`). The notebook samples a balanced subset (`MAX_VIDEOS_PER_CLASS`).

### 4. Preventing data leakage (½–1 page) — a core section

| Risk | Control in this project | Where |
|---|---|---|
| Frames of one video in train and test | split per video *before* frame extraction; every later artefact derives from `splits.json` | `src/data/extract_frames.py` |
| Same identity / source footage across splits | group split, `group_regex: "^(.+?)__"`: Celeb-DF target identity, DFDC original video | `src/data/prepare_dataset.py` |
| Silent reshuffle when data changes | `splits.json` is reused; a changed video set stops the run (`--force-split` to rebuild) | `build_or_load_splits` |
| Model selection on test | early stopping and checkpoint choice on **val ROC-AUC** only; test is evaluated once | `train_classifier.py`, `evaluate_ablation.py` |
| Threshold tuned on test | fixed at 0.5 in the config | `training.threshold` |
| Shortcut from augmentation | random augmentation is drawn once per clip, so it cannot create fake "flicker" the RNN could learn | `src/data/transforms.py` |

Tests enforce it (`tests/test_pipeline.py`, `tests/test_split_and_sampling.py`,
`tests/test_prepare_dataset.py`):

* no video ID in two splits;
* frames, crops and detection images follow the split;
* group splits keep every identity in exactly one split.

### 5. Models (1–1½ pages)

All three models share the same frame encoder, the same MLP head design and the same training recipe; only
the temporal module changes (`src/models/architectures.py`).

| Model | Temporal module | Video logit | Params (EfficientNet-B0) |
|---|---|---|---|
| `cnn_only` | none | mean of 16 per-frame logits (MLP 1280 → 256 → 64 → 1) | ≈ 4.35 M |
| `cnn_bilstm` | 2-layer Bi-LSTM, 256 units per direction | additive attention → LayerNorm → Dropout → MLP | ≈ 8.95 M |
| `cnn_bigru` | 2-layer Bi-GRU, 256 units per direction | same as above | ≈ 7.77 M |

The parameter counts come from `count_parameters`; check them in `ablation_summary.md`.

**Talking points:**
* **Shared frame encoder.** EfficientNet-B0 is applied time-distributed: `(B·T, 3, 224, 224)` → global average
  pool → `(B, T, 1280)`, with feature dropout 0.2.
* **Temporal attention.** `a_t = softmax(vᵀ tanh(W h_t))`, `c = Σ_t a_t h_t`. It learns which frames matter
  instead of weighting all equally. The weights are shown in the dashboard and saved per frame in
  `frames.csv`.
* **Bidirectional.** A frame's evidence depends on what comes before and after it; at inference the whole
  clip is available, so there is no causality constraint.
* **LSTM vs GRU cost.** An LSTM has 4 gate blocks and a GRU has 3. With 1280-d inputs, the GRU saves about
  1.2 M parameters (≈ 25 % of the recurrent part). This is the parameter side of H2.
* **Mean pooling as the baseline.** `cnn_only` is the strongest *order-free* model with the same capacity per
  frame. Any gain of the RNNs is therefore attributable to temporal modelling, not to a bigger head.

### 6. Training and regularisation (1 page)

| Component | Setting | Why |
|---|---|---|
| Optimiser | AdamW, lr 3e-4, weight decay 1e-2; no decay on biases and norm layers | decoupled weight decay; regularising norms hurts |
| Partial fine-tuning | backbone frozen for 1 warm-up epoch, then the last 3 stages train at lr × 0.1 | protects ImageNet features while the new head is random |
| Schedule | CosineAnnealingLR to 1e-6 | smooth decay, no extra tuning |
| Regularisation | feature dropout 0.2, RNN dropout 0.3, head dropout 0.5, LayerNorm, weight decay, clip-consistent augmentation (crop, flip, colour jitter, JPEG q 50–95, blur), early stopping (patience 5 on val ROC-AUC) | small datasets overfit fast; JPEG / blur mimic upload re-encoding |
| Stability | gradient clipping (norm 1.0), non-finite-loss guard, fp16 autocast + GradScaler on CUDA | RNN gradients; speed on T4 |
| Reproducibility | fixed seed, deterministic cuDNN, model config stored in each checkpoint, run config saved by the notebook | re-runnable results |

**Talking point — a failure caught during development.**
* *Symptom:* during smoke testing, every video got exactly the same score (ROC-AUC 0.5).
* *Cause:* frozen, randomly initialised backbone stages with BatchNorm in eval mode. Their default running
  statistics shrank activations to ~1e-14, so all inputs produced identical features.
* *Fix:* partial fine-tuning applies only on top of pretrained weights. Without them the whole backbone trains,
  with cumulative BatchNorm statistics.
* *Lesson:* freezing and BatchNorm mode interact. Check feature variance, not just the loss.

### 7. Ablation design and evaluation (1 page)

**Controlled variables:**
* data: the same split, frames and crops;
* the backbone and its fine-tuning schedule;
* the head design, optimiser, schedule, epochs budget and early-stopping rule;
* the seed.

**Independent variable:** the temporal module, as `--model {cnn_only, cnn_bilstm, cnn_bigru}`.

**Metrics** (`src/training/metrics.py`, held-out test videos):

| Metric | Why |
|---|---|
| **ROC-AUC** | threshold-free ranking quality; the primary metric and the early-stopping monitor |
| **F1**, precision, recall | quality at the fixed 0.5 threshold; recall = fakes caught |
| Balanced accuracy, PR-AUC | robust to class imbalance |
| Confusion matrix (counts + row-normalised) | the kind of error made: false alarms vs missed fakes |
| 95 % bootstrap CI (accuracy, F1, ROC-AUC) | 1000 percentile-bootstrap resamples of test **videos**. Class-dependent metrics only use resamples containing both classes, so F1 is not biased towards 0. |
| Params, latency per video | cost side of the comparison |

**Talking points:**
* **Read overlapping CIs carefully.** If the intervals overlap heavily, say the difference is not established
  at this test size. With ~90 test videos, a ±0.05–0.10 interval on ROC-AUC is normal.
* **A paired comparison would be stronger.** A paired bootstrap of the AUC *difference* on the same resampled
  videos, or DeLong's test, is a natural extension; it is not implemented here.
* **Report the training curves.** Show the epoch early stopping chose and the train/val gap, which is your
  evidence of over- or under-fitting.

### 8. Results (1 page)
* **Table 2:** `reports/metrics/ablation_summary.md` (also `.csv`; full detail in `ablation_results.json`).
* **Figure:** `training_curves.png` (train vs val loss and accuracy per model).
* **Figure:** `roc_curves.png` (all three models with AUC).
* **Figure:** `confusion_matrices.png` (counts and normalised).
* **Optional:** per-video predictions (`test_predictions_<model>.csv`) to list the hardest videos, and their
  attention weights or Grad-CAM in the dashboard.

### 9. Discussion (1 page)
* **H1 and H2.** Was H1 supported (ROC-AUC with CIs)? Was H2 (GRU vs LSTM at lower cost)?
* **Gain vs cost.** If the RNNs win, is the gain worth about 2× the parameters and the extra latency?
* **Attention behaviour.** Do the attention weights concentrate on a few frames, e.g. those with motion
  blur or occlusion, or spread evenly? Even weights suggest little temporal signal in this data.
* **Failure analysis.** Are false negatives high-quality fakes? Are false positives low-quality real videos
  where compression looks like manipulation?

### 10. Limitations and future work
* **Data size.** The free-GPU subset (~600 videos) is small; repeat with more videos and several seeds, and
  report the mean ± std across seeds.
* **Frame sampling.** 16 uniform frames may miss short glitches. Try denser sampling or temporal
  transformers.
* **Cross-dataset generalisation** (Celeb-DF → DFDC) is the real test for deployment.
* **Calibration.** Reliability diagrams or temperature scaling would make the confidence percentage trustworthy.

---

## Likely questions and short answers

* **Why not just average more frames in `cnn_only`?** Averaging is permutation-invariant; it cannot use order
  or change between frames. That is exactly what the ablation isolates.
* **Why bidirectional if real-time detection matters?** The task is offline, whole-clip classification.
  For streaming you would use a unidirectional RNN and accept some loss.
* **Why `pos_weight` and balanced sampling at the same time?** Sampling balances the subset. `pos_weight`
  keeps the loss correct if the train split still ends up uneven after the group split.
* **How do you know the model isn't learning identities?** Group splits keep identities out of test, and the
  tests check it. Grad-CAM shows whether attention sits on the face or on the background.
* **Why ROC-AUC for early stopping instead of loss?** AUC is the reported metric and ignores calibration
  drift. Validation loss can rise from over-confidence while ranking still improves.

## Reproduce the numbers

```powershell
python -m src.training.train_classifier --model cnn_only
python -m src.training.train_classifier --model cnn_bilstm
python -m src.training.train_classifier --model cnn_bigru
python -m src.training.evaluate_ablation
```

Or run [notebooks/train_on_gpu.ipynb](../notebooks/train_on_gpu.ipynb) on Kaggle / Colab, which also records
the exact run configuration in `configs/gpu_run.yaml`.
