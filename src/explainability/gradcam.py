"""Grad-CAM for the video classifiers (Selvaraju et al., 2017).

Target layer: the **final convolutional block** of the shared CNN backbone
(EfficientNet-B0 ``features[8]``, the 1x1 head conv with 1280 channels; ResNeXt50
``layer4``). The backbone runs time-distributed, so the hook sees activations
``A`` of shape ``(T, C, h, w)`` for the whole clip.

The explained score is the **video-level** logit (or its negative when the
explained class is REAL), so gradients flow back through the temporal module
(Bi-LSTM / Bi-GRU + attention, or the mean over frame logits). Each frame gets
its own map, and frames the temporal model relies on get stronger maps::

    alpha_{t,c} = mean_{i,j} d score / d A_{t,c,i,j}
    CAM_t       = ReLU( sum_c alpha_{t,c} * A_{t,c} )

Each map is upsampled to the crop size and scaled to [0, 1] per frame (where
the model looked in that frame); ``frame_energy`` keeps the un-normalised mean
activation so frames can still be ranked by how much evidence they carry.

Facial regions: the crops are square boxes around the detected face with a fixed
margin (``face_detection.crop_margin``), so a fixed template locates the eyes,
nose, mouth, jawline, the face boundary (where face-swap blending seams sit) and
the background. :func:`region_attribution` reports the share of Grad-CAM mass
per region. The template is approximate; it does not use facial landmarks.

Usage (figure for the test videos)::

    python -m src.explainability.gradcam --model cnn_bilstm --smoke-test
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.utils.io import get_logger, write_json

log = get_logger(__name__)

REGIONS = ("eyes", "nose", "mouth", "jawline / chin", "face boundary", "cheeks", "forehead", "background")


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def final_conv_block(model: nn.Module) -> nn.Module:
    """Last stage of the shared frame encoder (see module docstring)."""
    return model.encoder.stages[-1]


@contextmanager
def _rnn_backward_allowed(device: torch.device):
    """cuDNN refuses RNN backward in eval mode; fall back to native kernels here."""
    if device.type == "cuda":
        with torch.backends.cudnn.flags(enabled=False):
            yield
    else:
        yield


@dataclass
class CAMResult:
    cams: np.ndarray          # (T, H, W) float32 in [0, 1], scaled per frame
    frame_energy: np.ndarray  # (T,) mean un-normalised CAM per frame (relative frame importance)
    logit: float
    prob_fake: float
    target: str               # "fake" | "real": the class whose evidence is shown


class VideoGradCAM:
    """Grad-CAM over a whole clip for :mod:`src.models.architectures` models."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        self.layer = target_layer or final_conv_block(model)

    def __call__(self, x: torch.Tensor, target: str = "predicted", threshold: float = 0.5) -> CAMResult:
        """``x``: normalised clip ``(T, 3, H, W)`` or ``(1, T, 3, H, W)``.
        ``target``: "predicted" (default), "fake" or "real"."""
        if x.dim() == 4:
            x = x.unsqueeze(0)
        if x.shape[0] != 1:
            raise ValueError("Grad-CAM explains one clip at a time")
        store: dict[str, torch.Tensor] = {}

        def hook(_m, _inp, out):
            # Re-root the graph at this layer: gradients w.r.t. the activations are
            # available even when the backbone parameters are frozen.
            a = out.detach().requires_grad_(True)
            store["a"] = a
            return a

        was_training = self.model.training
        self.model.eval()
        handle = self.layer.register_forward_hook(hook)
        try:
            with torch.enable_grad(), _rnn_backward_allowed(x.device):
                logit = self.model(x)["logit"][0]
                p = float(torch.sigmoid(logit.detach()).item())
                cls = ("fake" if p >= threshold else "real") if target == "predicted" else target
                score = logit if cls == "fake" else -logit
                (grads,) = torch.autograd.grad(score, store["a"])
        finally:
            handle.remove()
            self.model.train(was_training)

        a = store["a"].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)                 # (T, C, 1, 1)
        cam = F.relu((weights * a).sum(dim=1, keepdim=True))           # (T, 1, h, w)
        energy = cam.mean(dim=(1, 2, 3))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        return CAMResult(cam.cpu().numpy().astype(np.float32), energy.cpu().numpy().astype(np.float32),
                         float(logit.detach().item()), p, cls)


def overlay_cam(img_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.55,
                colormap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
    """Blend a heatmap onto a crop. Opacity follows the CAM value, so regions the
    model ignored keep the original pixels and the overlay stays readable."""
    cam = cv2.resize(cam.astype(np.float32), (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), colormap).astype(np.float32)
    a = (alpha * np.clip((cam - 0.1) / 0.5, 0.0, 1.0))[..., None]
    return np.clip(img_bgr.astype(np.float32) * (1 - a) + heat * a, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Facial region template
# ---------------------------------------------------------------------------
def face_region_map(size: int, margin: float) -> np.ndarray:
    """``(size, size)`` int map indexing :data:`REGIONS` for a square crop whose
    face box was expanded by ``margin`` on each side. Coordinates (u, v) are
    relative to the face box (0..1 inside it); earlier rules take priority."""
    lo = margin / (1 + 2 * margin)
    span = 1 / (1 + 2 * margin)
    g = (np.arange(size) + 0.5) / size
    u = ((g - lo) / span)[None, :].repeat(size, 0)
    v = ((g - lo) / span)[:, None].repeat(size, 1)
    inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)

    rules = [
        ("eyes", (v >= 0.22) & (v < 0.45) & (u >= 0.12) & (u <= 0.88)),
        ("nose", (v >= 0.45) & (v < 0.65) & (u >= 0.33) & (u <= 0.67)),
        ("mouth", (v >= 0.65) & (v < 0.85) & (u >= 0.25) & (u <= 0.75)),
        ("jawline / chin", (v >= 0.82) & (v <= 1.08) & (u >= 0.05) & (u <= 0.95)),
        ("face boundary", (u >= -0.12) & (u <= 1.12) & (v >= -0.12) & (v <= 1.12)
         & ~((u > 0.08) & (u < 0.92) & (v > 0.06))),
        ("cheeks", inside & (v >= 0.45)),
        ("forehead", inside & (v < 0.22)),
        ("forehead", inside),  # remaining interior strip beside the eyes
    ]
    out = np.full((size, size), REGIONS.index("background"), np.int8)
    assigned = np.zeros((size, size), bool)
    for name, mask in rules:
        m = mask & ~assigned
        out[m] = REGIONS.index(name)
        assigned |= m
    return out


def region_attribution(cams: np.ndarray, region_map: np.ndarray) -> dict[str, dict[str, float]]:
    """Share of the total Grad-CAM mass (all frames, each normalised) per region, and its
    intensity relative to a uniform map (``> 1`` = more attention than the
    region's area alone would give it)."""
    if cams.shape[-2:] != region_map.shape:
        cams = np.stack([cv2.resize(c, region_map.shape[::-1]) for c in cams])
    total = float(cams.sum()) or 1.0
    out = {}
    for i, name in enumerate(REGIONS):
        mask = region_map == i
        area = float(mask.mean())
        if area == 0:
            continue
        share = float(cams[:, mask].sum()) / total
        out[name] = {"share": round(share, 4), "area": round(area, 4), "relative_intensity": round(share / area, 3)}
    return out


def top_region_per_frame(cams: np.ndarray, region_map: np.ndarray) -> list[str]:
    """Region with the highest mean CAM value in each frame (background excluded)."""
    names = []
    for c in cams:
        best, best_v = "background", -1.0
        for i, name in enumerate(REGIONS[:-1]):
            mask = region_map == i
            if mask.any():
                val = float(c[mask].mean())
                if val > best_v:
                    best, best_v = name, val
        names.append(best)
    return names


# ---------------------------------------------------------------------------
# CLI: Grad-CAM figure for the test videos
# ---------------------------------------------------------------------------
def make_gradcam_figure(cfg: Mapping, smoke_test: bool, model_name: str, device: str, n_videos: int = 4,
                        n_frames: int = 8) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data.dataset import FaceSequenceDataset
    from src.data.transforms import build_transforms, denormalize
    from src.models.architectures import MODEL_LABELS, load_classifier
    from src.utils.config import get_paths

    paths = get_paths(cfg)
    ckpt_dir, metrics_dir, fig_dir = paths.outputs(smoke_test)
    model, meta = load_classifier(ckpt_dir / f"classifier_{model_name}_best.pth", device)
    ds = FaceSequenceDataset(paths.faces, "test", build_transforms(cfg, train=False), "sequence", meta["num_frames"])
    cam_fn = VideoGradCAM(model)
    fd = cfg["face_detection"]
    rmap = face_region_map(int(cfg["preprocessing"]["image_size"]), float(fd.get("crop_margin", 0.3)))
    classes = cfg["data"]["classes"]

    picks = list(range(min(n_videos, len(ds))))
    cell = 1.5
    fig, axes = plt.subplots(2 * len(picks), n_frames, figsize=(cell * n_frames, (2 * cell + 0.55) * len(picks) + 0.5),
                             squeeze=False, gridspec_kw={"wspace": 0.04, "hspace": 0.22})
    summary = {}
    for row, i in enumerate(picks):
        item = ds[i]
        res = cam_fn(item["x"].to(device), threshold=float(meta.get("threshold", 0.5)))
        t_idx = np.linspace(0, len(res.cams) - 1, n_frames).round().astype(int)
        faces = (denormalize(item["x"], cfg).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)[..., ::-1]
        for col, t in enumerate(t_idx):
            axes[2 * row, col].imshow(faces[t][..., ::-1])
            axes[2 * row + 1, col].imshow(overlay_cam(np.ascontiguousarray(faces[t]), res.cams[t])[..., ::-1])
            axes[2 * row + 1, col].set_xlabel(f"frame {t}", fontsize=7, color="#666666")
        truth = classes[int(item["y"])]
        axes[2 * row, 0].set_title(
            f"{item['video_id']}  |  true: {truth}  |  P(fake) = {res.prob_fake:.2f}  |  explaining: {res.target}",
            loc="left", fontsize=8, color="#191919")
        summary[item["video_id"]] = {"label": truth, "prob_fake": round(res.prob_fake, 4), "target": res.target,
                                     "regions": region_attribution(res.cams, rmap)}
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Grad-CAM - {MODEL_LABELS[model_name]} (final conv block, test videos)", x=0.01, ha="left",
                 fontsize=10, color="#191919")
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.5 / fig.get_figheight(), bottom=0.03)
    out = fig_dir / f"gradcam_{model_name}.png"
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    write_json(metrics_dir / f"gradcam_regions_{model_name}.json", summary)
    log.info("Grad-CAM figure -> %s", out)
    return out


def main(argv: list[str] | None = None) -> None:
    from src.models.architectures import MODEL_NAMES
    from src.utils.config import load_config
    from src.utils.seed import get_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--model", choices=MODEL_NAMES, default="cnn_bilstm")
    ap.add_argument("--videos", type=int, default=4)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, smoke_test=args.smoke_test)
    device = args.device or ("cpu" if args.smoke_test else get_device(cfg["project"].get("device", "auto")))
    make_gradcam_figure(cfg, args.smoke_test, args.model, device, args.videos)


if __name__ == "__main__":
    main()
