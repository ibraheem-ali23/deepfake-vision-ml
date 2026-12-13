"""Image-forensics views of face crops: Error Level Analysis and SRM-style
high-pass residuals.

* **ELA** re-saves the image as JPEG at a known quality and shows the absolute
  difference. Regions that were compressed differently from the rest (pasted or
  re-rendered faces, blending seams) re-compress differently and stand out.
* **SRM residuals** suppress image content with a fixed 3x3 high-pass kernel
  (from the Spatial Rich Model steganalysis filters), leaving the noise and
  interpolation traces that face-swap blending and resampling disturb.

Both are optional preprocessing / visualisation tools; they never modify the
dataset on disk.

Usage::

    python -m src.data.forensics --smoke-test          # figure from synthetic crops
    python -m src.data.forensics --split test --per-class 6
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np

from src.utils.config import get_paths, load_config
from src.utils.io import get_logger, imread, read_json, write_json

log = get_logger(__name__)

# 3x3 high-pass kernels from the SRM filter bank (Fridrich & Kodovsky, 2012).
SRM_KERNELS: dict[str, np.ndarray] = {
    "first_order": np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], np.float32),
    "second_order": np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], np.float32) / 2.0,
    "square3x3": np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], np.float32) / 4.0,
}


def error_level_analysis(img_bgr: np.ndarray, quality: int = 90) -> np.ndarray:
    """Absolute difference between the image and its JPEG re-compression,
    as float32 (H, W, 3) on the 0-255 scale (not yet amplified)."""
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise IOError("JPEG encoding failed")
    recompressed = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return np.abs(img_bgr.astype(np.float32) - recompressed.astype(np.float32))


def srm_residual(img_bgr: np.ndarray, kernel: str = "square3x3", truncate: float | None = None) -> np.ndarray:
    """High-pass residual of the luminance channel, float32 (H, W), signed."""
    if kernel not in SRM_KERNELS:
        raise ValueError(f"unknown SRM kernel '{kernel}', choose from {list(SRM_KERNELS)}")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    res = cv2.filter2D(gray, cv2.CV_32F, SRM_KERNELS[kernel], borderType=cv2.BORDER_REFLECT)
    if truncate is not None:
        res = np.clip(res, -truncate, truncate)
    return res


def to_display(x: np.ndarray, percentile: float = 99.0, colormap: int | None = None) -> np.ndarray:
    """Map a non-negative map (or |signed residual|) to uint8 for display,
    scaling by a high percentile so a few outliers don't wash it out."""
    x = np.abs(x)
    if x.ndim == 3:
        x = x.max(axis=2)
    hi = float(np.percentile(x, percentile)) or 1.0
    u8 = np.clip(x / hi * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8, colormap) if colormap is not None else u8


def forensic_energy(img_bgr: np.ndarray, quality: int = 90, kernel: str = "square3x3") -> dict[str, float]:
    """Scalar summaries: mean ELA level and RMS of the SRM residual."""
    return {
        "ela_mean": float(error_level_analysis(img_bgr, quality).mean()),
        "srm_rms": float(np.sqrt(np.mean(srm_residual(img_bgr, kernel) ** 2))),
    }


def make_forensics_figure(cfg: Mapping, faces_root: Path, split: str, per_class: int, out_png: Path) -> dict:
    """Grid of crop | ELA | SRM residual for ``per_class`` real and fake videos,
    plus per-class mean energies over every crop of the split."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fcfg = cfg.get("forensics", {})
    q, kern, trunc = int(fcfg.get("ela_quality", 90)), fcfg.get("srm_kernel", "square3x3"), fcfg.get("srm_truncate")
    videos = [v for v in read_json(faces_root / "manifest.json")["videos"] if v["split"] == split]
    classes = list(cfg["data"]["classes"])

    # quantitative summary over all crops of the split
    stats: dict[str, dict[str, float]] = {}
    for label in classes:
        vals = [forensic_energy(imread(faces_root / f), q, kern) for v in videos if v["label"] == label for f in v["frames"]]
        if vals:
            stats[label] = {k: round(float(np.mean([d[k] for d in vals])), 4) for k in vals[0]}
            stats[label]["n_crops"] = len(vals)

    picks = [(lbl, v) for lbl in classes for v in [v for v in videos if v["label"] == lbl][:per_class]]
    if not picks:
        raise RuntimeError(f"No face crops for split '{split}'")
    fig, axes = plt.subplots(len(picks), 3, figsize=(7.5, 2.5 * len(picks)), squeeze=False)
    for row, (label, v) in enumerate(picks):
        img = imread(faces_root / v["frames"][len(v["frames"]) // 2])
        ela = to_display(error_level_analysis(img, q))
        srm = to_display(srm_residual(img, kern, trunc))
        panels = [(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), None, f"{label}  ({v['video_id'][-18:]})"),
                  (ela, "inferno", f"ELA (q={q})"),
                  (srm, "gray", f"SRM residual ({kern})")]
        for col, (im, cmap, title) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(im, cmap=cmap)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    log.info("Saved %s", out_png)
    return {"split": split, "ela_quality": q, "srm_kernel": kern, "per_class_mean": stats, "figure": str(out_png)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--per-class", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, smoke_test=args.smoke_test)
    paths = get_paths(cfg)
    _, metrics_dir, fig_dir = paths.outputs(args.smoke_test)
    per_class = args.per_class or int(cfg.get("forensics", {}).get("samples_per_class", 4))
    summary = make_forensics_figure(cfg, paths.faces, args.split, per_class, fig_dir / "forensics_ela_srm.png")
    write_json(metrics_dir / "forensics_summary.json", summary)
    log.info("Per-class forensic energy: %s", summary["per_class_mean"])


if __name__ == "__main__":
    main()
