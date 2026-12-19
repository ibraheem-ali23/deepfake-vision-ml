# Advanced Machine Learning course — report guide

This guide outlines a report for the Advanced ML course and lists talking points for each section. Every
design choice links to the code, and every number comes from a file the run writes. The numbers are from the
Kaggle run on Celeb-DF v2 whose outputs are in `checkpoints/` and `reports/`. Smoke-test outputs
(`reports/*/smoke/`, 2 epochs on 12 synthetic videos) only show that the pipeline runs; do not report them as
findings.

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
* **Data** (`data/raw/prepare_manifest.json`, `data/splits.json` → `counts`):
  * Celeb-DF v2, 300 real and 300 fake videos sampled with seed 42 from the 890 real and 5,639 fake
    available.
  * Train / val / test is 417 / 94 / 89 videos: 202 / 50 / 48 real and 215 / 44 / 41 fake.
  * `pos_weight` = 202 / 215 = 0.94.

### 4. Preventing data leakage (½–1 page) — a core section

| Risk | Control in this project | Where |
|---|---|---|
| Frames of one video in train and test | split per video *before* frame extraction; every later artefact derives from `splits.json` | `src/data/extract_frames.py` |
| Same target identity / source footage across splits | group split, `group_regex: "^(.+?)__"`: Celeb-DF target identity, DFDC original video (163 groups in this run) | `src/data/prepare_dataset.py` |
| Same *swapped-in* face across splits | **not controlled** — see below | — |
| Silent reshuffle when data changes | `splits.json` is reused; a changed video set stops the run (`--force-split` to rebuild) | `build_or_load_splits` |
| Model selection on test | early stopping and checkpoint choice on **val ROC-AUC** only; test is evaluated once | `train_classifier.py`, `evaluate_ablation.py` |
| Threshold tuned on test | fixed at 0.5 in the config | `training.threshold` |
| Shortcut from augmentation | random augmentation is drawn once per clip, so it cannot create fake "flicker" the RNN could learn | `src/data/transforms.py` |

Tests enforce it (`tests/test_pipeline.py`, `tests/test_split_and_sampling.py`,
`tests/test_prepare_dataset.py`):

* no video ID in two splits;
* frames, crops and detection images follow the split;
* group splits keep every group (target identity or source video) in exactly one split.

**The remaining gap — report it.**
* *What leaks.* A Celeb-DF fake such as `id2_id21_0000` shows person id21's face on id2's video. The group is
  the target (id2), so id21 can be in another split. In this run, 40 of the 59 identities occur in more than
  one split, and 64 of the 89 test videos involve an identity that also occurs in training.
* *Why it isn't fixed.* A per-face split is not possible here: linked through their swaps, the identities
  form only 8 groups, and the largest holds 307 of the 496 Celeb-DF videos.
* *Can its effect be measured?* Not from this split. The 25 test videos with no identity seen in training are
  24 real and 1 fake, so their accuracy or AUC says nothing.
* *How to word it.* "Leakage-free per video and per target identity". Do not claim "identity-disjoint".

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
| Regularisation | feature dropout 0.2, RNN dropout 0.3, head dropout 0.5, LayerNorm, weight decay, clip-consistent augmentation (crop, flip, colour jitter, JPEG q 50–95, blur), early stopping on val ROC-AUC | small datasets overfit fast; JPEG / blur mimic upload re-encoding |
| This run (`configs/gpu_run.yaml`) | 12 epochs, batch 8, patience 4, about 36 s per epoch, about 7 min per model | fits a free GPU session |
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
  at this test size. With 89 test videos the ROC-AUC intervals here are 0.12–0.14 wide (about ±0.065).
* **A paired comparison would be stronger.** A paired bootstrap of the AUC *difference* on the same resampled
  videos, or DeLong's test, is a natural extension; it is not implemented here.
* **Report the training curves.** Show the epoch early stopping chose and the train/val gap, which is your
  evidence of over- or under-fitting.
  * *In this run,* the best epochs were 11 (CNN only), 9 (Bi-LSTM) and 11 (Bi-GRU), out of 12. Early stopping
    never triggered: the epoch budget, not patience, ended training.

### 8. Results (1 page)

**Table 2** (from `reports/metrics/ablation_summary.md`; 89 test videos, 48 real and 41 fake, threshold 0.5):

| Model | Params (M) | Accuracy [95% CI] | Precision | Recall | F1 [95% CI] | ROC-AUC [95% CI] | PR-AUC | Bal. acc. | TN/FP/FN/TP |
|---|---|---|---|---|---|---|---|---|---|
| CNN only | 4.35 | 0.820 [0.730, 0.888] | **0.903** | 0.683 | 0.778 [0.657, 0.871] | **0.911** [0.841, 0.962] | **0.914** | 0.810 | 45/3/13/28 |
| CNN + Bi-LSTM | 8.95 | 0.775 [0.685, 0.865] | 0.744 | **0.780** | 0.762 [0.657, 0.857] | 0.898 [0.825, 0.954] | 0.903 | 0.776 | 37/11/9/32 |
| CNN + Bi-GRU | 7.77 | **0.831** [0.742, 0.910] | 0.861 | 0.756 | **0.805** [0.687, 0.897] | 0.890 [0.814, 0.953] | 0.900 | **0.826** | 43/5/10/31 |

**Training and validation:**

| Model | Best val ROC-AUC (epoch) | Train ROC-AUC, last epoch | Val loss, epoch 1 → 12 | Inference (ms/video, GPU) |
|---|---|---|---|---|
| CNN only | 0.805 (11) | 0.977 | 0.697 → 0.724 | 18.8 |
| CNN + Bi-LSTM | 0.784 (9) | 0.975 | 0.706 → 1.011 | 19.6 |
| CNN + Bi-GRU | 0.824 (11) | 0.974 | 0.698 → 0.748 | 19.9 |

* **Figures:**
  * `training_curves.png` (train vs val loss and accuracy per model);
  * `roc_curves.png`;
  * `confusion_matrices.png`.
* **Per-video predictions:** `test_predictions_<model>.csv`.
  * 61 of the 89 test videos are classified correctly by all three models.
  * 9 are misclassified by all three (6 fake, 3 real); these are the hardest cases to show.
* **Attention weights.** They are not saved in `reports/`. Show them for chosen test videos from the
  dashboard (per-frame attention in `frames.csv`).

### 9. Discussion (1 page)
* **H1 (temporal model beats per-frame CNN): not supported.**
  * CNN only has the highest ROC-AUC (0.911) and PR-AUC.
  * The Bi-GRU has the best accuracy (0.831), F1 (0.805) and balanced accuracy (0.826).
  * All ROC-AUC intervals overlap almost entirely ([0.841, 0.962], [0.825, 0.954], [0.814, 0.953]).
  * *Honest conclusion:* at 89 test videos and 12 epochs, adding a recurrent module gives no measurable
    gain, which suggests that most of the usable signal in this data is in individual frames.
* **H2 (GRU matches LSTM at lower cost): supported, cautiously.**
  * The Bi-GRU has 13 % fewer parameters (7.77 M vs 8.95 M).
  * It is better on every threshold metric: accuracy +0.056, F1 +0.043, 6 fewer false positives.
  * Its ROC-AUC is equal within noise (0.890 vs 0.898).
  * Its best validation ROC-AUC is also higher (0.824 vs 0.784).
* **Precision vs recall.**
  * CNN only is conservative: 3 false alarms but 13 missed fakes (recall 0.683).
  * The Bi-LSTM catches the most fakes (recall 0.780) at the cost of 11 false alarms.
  * Which is preferable depends on the use case: moderation favours recall, publication checks favour
    precision.
* **Overfitting is the main problem.**
  * Train ROC-AUC reaches about 0.975 while validation peaks at 0.78–0.82.
  * Validation *loss* rises for the Bi-LSTM (0.71 → 1.01) even as its validation AUC improves. Predictions
    become over-confident while ranking still gets better.
  * This is direct evidence for monitoring ROC-AUC rather than loss.
  * Remedies worth naming: more videos (5,639 fakes were available, only 300 used), stronger augmentation,
    and fewer trainable backbone stages.
* **Validation vs test.**
  * Test ROC-AUC (0.89–0.91) is higher than the best validation ROC-AUC (0.78–0.82).
  * With 94 validation and 89 test videos split by group, this is sampling variance between splits, not a
    sign of tuning on test: test was evaluated once.
  * Present it as further evidence that differences of a few hundredths are noise.
* **Gain vs cost.** The RNNs double the parameters (4.35 M → 7.8–9.0 M) but add only about 1 ms per video on
  GPU (18.8 → 19.6–19.9 ms), because the backbone dominates the cost. Cost is not the reason to prefer the
  baseline; the lack of a measurable gain is.
* **Failure analysis.** Look at the 9 videos all three models get wrong, in the dashboard:
  * Are the missed fakes high-quality swaps with clean boundaries? Grad-CAM in the CV guide shows the two
    missed fakes it covers being judged REAL from the face interior.
  * Are the false alarms low-quality real videos?
  * By source, CNN only and the Bi-GRU each produce 1 false alarm on the 15 YouTube-real test videos; on the
    33 Celeb-real ones, they produce 2 and 4.

### 10. Limitations and future work
* **Data size.** The free-GPU subset (600 videos, 89 in test) is small; repeat with more videos and several
  seeds, and report the mean ± std across seeds.
* **Swapped-in identities.** The split is per target identity, so test faces can occur in training fakes
  (section 4).
* **Training budget.** 12 epochs; the best epoch was at or near the end, so a longer schedule with stronger
  regularisation is worth trying.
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
* **How do you know the model isn't learning identities?**
  * *Partly.* Group splits keep every video and every target identity's real clips out of test, and the tests
    check it.
  * *Not fully.* Faces swapped into training fakes can belong to test people (64 of 89 test videos involve
    such an identity), so identity cues cannot be ruled out.
  * *How Grad-CAM helps.* It shows whether evidence sits on the blending boundary or on identity-specific
    features.
* **Why ROC-AUC for early stopping instead of loss?** AUC is the reported metric and ignores calibration
  drift. Validation loss can rise from over-confidence while ranking still improves. In this run, the
  Bi-LSTM's validation loss went from 0.66 (epoch 5) to 0.90 at its best-AUC epoch (9).

## Reproduce the numbers

```powershell
python -m src.training.train_classifier --model cnn_only
python -m src.training.train_classifier --model cnn_bilstm
python -m src.training.train_classifier --model cnn_bigru
python -m src.training.evaluate_ablation
```

Or run [notebooks/train_on_gpu.ipynb](../notebooks/train_on_gpu.ipynb) on Kaggle / Colab, which also records
the exact run configuration in `configs/gpu_run.yaml`.
