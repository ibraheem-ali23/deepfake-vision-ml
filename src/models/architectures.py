"""Video-level deepfake classifiers for the temporal ablation study.

All three models share the same frame encoder (CNN backbone + global average
pooling) and the same dense MLP head design, so the ablation isolates the
effect of temporal modelling:

* ``cnn_only``   - per-frame CNN + MLP -> frame logits -> **mean pooling** over T.
  Spatial baseline: no temporal information beyond averaging.
* ``cnn_bilstm`` - frame features -> 2-layer **Bi-LSTM** -> temporal attention
  pooling -> LayerNorm + Dropout -> MLP.
* ``cnn_bigru``  - identical, with a 2-layer **Bi-GRU** (fewer gates/parameters).

Input ``x``: ``(B, T, 3, H, W)`` normalised float. Every model returns a dict
with ``"logit"`` ``(B,)`` - the video-level logit for P(fake) - plus
``"frame_logits"`` ``(B, T)`` (cnn_only) or ``"attention"`` ``(B, T)`` (RNN models).

Partial fine-tuning: the backbone is split into stages; only the last
``trainable_blocks`` stages receive gradients (``-1`` = all, ``0`` = frozen).
Frozen stages are kept in eval mode so their BatchNorm statistics stay fixed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import nn

MODEL_NAMES = ("cnn_only", "cnn_bilstm", "cnn_bigru")
BACKBONES = ("efficientnet_b0", "resnext50_32x4d")
MODEL_LABELS = {"cnn_only": "CNN only", "cnn_bilstm": "CNN + Bi-LSTM", "cnn_bigru": "CNN + Bi-GRU"}


# ---------------------------------------------------------------------------
# Shared frame encoder
# ---------------------------------------------------------------------------
class FrameEncoder(nn.Module):
    """CNN backbone -> global average pool -> ``(N, out_dim)`` per image."""

    def __init__(self, name: str = "efficientnet_b0", pretrained: bool = True):
        super().__init__()
        import torchvision.models as tvm

        if name == "efficientnet_b0":
            m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            stages = list(m.features)  # stem, 7 MBConv stages, head conv
            self.out_dim = m.classifier[1].in_features
        elif name == "resnext50_32x4d":
            m = tvm.resnext50_32x4d(weights=tvm.ResNeXt50_32X4D_Weights.DEFAULT if pretrained else None)
            stages = [nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool), m.layer1, m.layer2, m.layer3, m.layer4]
            self.out_dim = m.fc.in_features
        else:
            raise ValueError(f"Unknown backbone '{name}'. Choose from {BACKBONES}")
        self.name = name
        self.stages = nn.ModuleList(stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.n_trainable = -1
        if not pretrained:
            # From scratch, the default EMA (momentum 0.1) leaves running statistics far
            # from the data after a few hundred steps, so eval-mode activations shrink
            # layer by layer. A cumulative average makes them exact for every batch seen.
            for mod in self.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.momentum = None

    def set_trainable_blocks(self, n: int) -> None:
        """Make only the last ``n`` stages trainable (-1 = all, 0 = none)."""
        total = len(self.stages)
        n = total if n < 0 else min(n, total)
        for i, stage in enumerate(self.stages):
            trainable = i >= total - n
            for p in stage.parameters():
                p.requires_grad_(trainable)
        self.n_trainable = n
        self.train(self.training)  # re-apply eval mode to frozen stages

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.n_trainable >= 0:
            total = len(self.stages)
            for i, stage in enumerate(self.stages):
                if i < total - self.n_trainable:
                    stage.eval()  # frozen BatchNorm keeps its running statistics
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage in self.stages:
            x = stage(x)
        return torch.flatten(self.pool(x), 1)


def mlp_head(in_dim: int, hidden_dims: Sequence[int], dropout: float, out_dim: int = 1) -> nn.Sequential:
    """Dense classifier: [Linear -> GELU -> Dropout] x len(hidden_dims) -> Linear."""
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class TemporalAttention(nn.Module):
    """Additive attention pooling over time: ``a_t = softmax(v^T tanh(W h_t))``,
    context ``= sum_t a_t h_t``."""

    def __init__(self, dim: int, attn_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.softmax(self.score(torch.tanh(self.proj(h))).squeeze(-1), dim=1)  # (B, T)
        return torch.bmm(w.unsqueeze(1), h).squeeze(1), w


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class _VideoModel(nn.Module):
    def __init__(self, encoder: FrameEncoder, feature_dropout: float):
        super().__init__()
        self.encoder = encoder
        self.feature_dropout = nn.Dropout(feature_dropout)

    def frame_features(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) -> (B, T, F): the CNN is applied time-distributed."""
        b, t = x.shape[:2]
        f = self.encoder(x.flatten(0, 1))
        return self.feature_dropout(f.view(b, t, -1))

    def classify(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        """Temporal module + head on precomputed frame features ``(B, T, F)``."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.classify(self.frame_features(x))


class CNNOnly(_VideoModel):
    def __init__(self, encoder: FrameEncoder, hidden_dims: Sequence[int], dropout: float, feature_dropout: float):
        super().__init__(encoder, feature_dropout)
        self.head = mlp_head(encoder.out_dim, hidden_dims, dropout)

    def classify(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        frame_logits = self.head(feats).squeeze(-1)  # (B, T)
        return {"logit": frame_logits.mean(dim=1), "frame_logits": frame_logits}


class CNNRNN(_VideoModel):
    def __init__(self, encoder: FrameEncoder, rnn_type: str, hidden_size: int, num_layers: int, bidirectional: bool,
                 rnn_dropout: float, attn_dim: int, hidden_dims: Sequence[int], dropout: float, feature_dropout: float):
        super().__init__(encoder, feature_dropout)
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[rnn_type]
        self.rnn = rnn_cls(encoder.out_dim, hidden_size, num_layers=num_layers, batch_first=True,
                           bidirectional=bidirectional, dropout=rnn_dropout if num_layers > 1 else 0.0)
        out = hidden_size * (2 if bidirectional else 1)
        self.attention = TemporalAttention(out, attn_dim)
        self.norm = nn.LayerNorm(out)
        self.dropout = nn.Dropout(dropout)
        self.head = mlp_head(out, hidden_dims, dropout)

    def classify(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        h, _ = self.rnn(feats)  # (B, T, 2H)
        ctx, w = self.attention(h)
        logit = self.head(self.dropout(self.norm(ctx))).squeeze(-1)
        return {"logit": logit, "attention": w}


def effective_trainable_blocks(cnn_cfg: Mapping) -> int:
    """Partial fine-tuning only makes sense on top of pretrained weights: frozen
    randomly-initialised stages (with BatchNorm in eval mode and default running
    statistics) shrink activations towards zero, so every input gets the same
    features. Without pretrained weights the whole backbone is trained."""
    if not cnn_cfg.get("pretrained", True):
        return -1
    return int(cnn_cfg.get("trainable_blocks", -1))


def build_model(name: str, cfg: Mapping, pretrained: bool | None = None) -> nn.Module:
    """Build one of :data:`MODEL_NAMES` from ``cfg['models']``. The backbone starts
    with ``trainable_blocks`` applied; the trainer may freeze it for warm-up."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
    m = cfg["models"]
    c, r, h = m["cnn"], m["rnn"], m["head"]
    use_pretrained = c["pretrained"] if pretrained is None else pretrained
    encoder = FrameEncoder(c["backbone"], use_pretrained)
    encoder.set_trainable_blocks(effective_trainable_blocks(c))
    common = {"hidden_dims": h["hidden_dims"], "dropout": float(h["dropout"]), "feature_dropout": float(c.get("feature_dropout", 0.0))}
    if name == "cnn_only":
        return CNNOnly(encoder, **common)
    return CNNRNN(encoder, "lstm" if name == "cnn_bilstm" else "gru", int(r["hidden_size"]), int(r["num_layers"]),
                  bool(r["bidirectional"]), float(r["dropout"]), int(r.get("attention_dim", 128)), **common)


def load_classifier(ckpt_path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild a trained classifier from ``classifier_<model>_best.pth`` (eval mode).
    The architecture comes from the checkpoint's own config, so it never depends
    on the current ``config.yaml``; ImageNet weights are not downloaded."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta = dict(ckpt["meta"])
    model = build_model(meta["model_name"], {"models": meta["models"]}, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta


def parameter_groups(model: nn.Module, lr: float, backbone_lr_mult: float, weight_decay: float) -> list[dict]:
    """AdamW groups: backbone vs rest (different lr), and no weight decay on
    biases / normalisation parameters. Includes currently-frozen parameters so
    they train once unfrozen."""
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        key = (name.startswith("encoder."), p.ndim > 1)
        groups.setdefault(key, []).append(p)
    out = []
    for (is_backbone, decay), params in groups.items():
        out.append({"params": params, "lr": lr * (backbone_lr_mult if is_backbone else 1.0),
                    "weight_decay": weight_decay if decay else 0.0, "name": f"{'backbone' if is_backbone else 'head'}_{'decay' if decay else 'no_decay'}"})
    return out


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
