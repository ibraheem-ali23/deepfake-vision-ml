# Phase 3 — Temporal ablation: CNN vs CNN + Bi-LSTM vs CNN + Bi-GRU

## Question

Does modelling the order of frames help detect deepfakes beyond what a per-frame
CNN sees? Three models are trained with the **same** backbone, head, data,
augmentation and training recipe; only the temporal module changes.

| Model | Temporal module | Video score |
|---|---|---|
| `cnn_only` | none | mean of the 16 per-frame logits |
| `cnn_bilstm` | 2-layer bidirectional LSTM (256 per direction) | temporal attention pooling |
| `cnn_bigru` | 2-layer bidirectional GRU (256 per direction) | temporal attention pooling |

```
(B, T=16, 3, 224, 224)
   └─ CNN backbone, time-distributed (EfficientNet-B0 | ResNeXt50-32x4d), global avg pool
      └─ (B, T, F) + feature dropout
         ├─ cnn_only : MLP per frame -> (B, T) logits -> mean over T
         └─ RNN      : Bi-LSTM / Bi-GRU -> (B, T, 512) -> attention a_t = softmax(v·tanh(W h_t))
                       -> context -> LayerNorm -> Dropout -> MLP -> logit
```

## Commands

```powershell
python -m src.training.train_classifier --model cnn_only   --smoke-test
python -m src.training.train_classifier --model cnn_bilstm --smoke-test
python -m src.training.train_classifier --model cnn_bigru  --smoke-test
python -m src.training.evaluate_ablation --smoke-test

# full runs (GPU + AMP, ImageNet-pretrained backbone downloaded on first use)
python -m src.training.train_classifier --model cnn_only
python -m src.training.train_classifier --model cnn_bilstm
python -m src.training.train_classifier --model cnn_bigru
python -m src.training.evaluate_ablation
```

## Data and augmentation

`FaceSequenceDataset` returns `x: (T, 3, 224, 224)` and `y ∈ {0 real, 1 fake}`.
The train transform is applied to the whole clip in one call, so all 16 frames get
the **same** random crop, horizontal flip, colour jitter, JPEG re-compression
(quality 50–95, p = 0.3) and Gaussian blur (p = 0.1) before ImageNet normalisation.
Per-frame randomness would create artificial flicker, a cue the temporal models
could learn instead of real manipulation artefacts. A unit test checks that
identical frames stay identical after augmentation.

## Training recipe (shared)

| Component | Setting |
|---|---|
| Loss | `BCEWithLogitsLoss(pos_weight = #real / #fake)` from the train split |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-2 (none on biases / norm layers) |
| Backbone | partial fine-tuning: frozen for 1 warm-up epoch, then last 3 stages trainable at lr × 0.1 |
| Schedule | CosineAnnealingLR to 1e-6 |
| Regularisation | feature dropout 0.2, RNN dropout 0.3, head dropout 0.5, weight decay, augmentation, early stopping |
| Stability | gradient clipping (norm 1.0), non-finite-loss guard |
| Precision | fp16 autocast + GradScaler on CUDA |
| Selection | best val ROC-AUC (`training.monitor`), patience 5 |

Partial fine-tuning assumes pretrained weights. When `pretrained: false` (smoke
tests) the whole backbone is trained with cumulative BatchNorm statistics, because
frozen randomly-initialised stages collapse every input to the same features.

## Evaluation (`evaluate_ablation.py`)

On the held-out **test** videos: accuracy, precision, recall, F1, balanced accuracy,
ROC-AUC, PR-AUC, confusion matrix, 95 % percentile-bootstrap CIs (accuracy, F1,
ROC-AUC; resampling videos), parameter counts and inference latency per video.

| Output | Content |
|---|---|
| `reports/metrics/classifier_<model>_history.{json,csv}` | per-epoch train/val loss, accuracy, F1, ROC-AUC, lr |
| `reports/metrics/ablation_summary.{md,csv}`, `ablation_results.json` | test metrics table |
| `reports/metrics/test_predictions_<model>.csv` | per-video P(fake) |
| `reports/figures/training_curves.png` (+ per model) | train vs val loss & accuracy |
| `reports/figures/confusion_matrices.png` | counts and row-normalised |
| `reports/figures/roc_curves.png` | ROC of all three models with AUC |
| `checkpoints/classifier_<model>_best.pth` | `{"meta", "state_dict"}` |

Smoke runs write into the `smoke` sub-folders. With 2 test videos and 2 epochs
the smoke numbers only show that the pipeline runs end to end; CIs are wide or
undefined by construction.
