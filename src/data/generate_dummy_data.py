"""Generate a tiny synthetic real/fake video dataset for CPU smoke tests.

Each clip shows a moving cartoon face drawn so that classic face detectors
(Haar, SSD, YuNet) can usually find it. "Fake" clips carry the kinds of
artefacts real deepfakes show, so later phases have a learnable (if trivial)
signal:

* a colour mismatch between the face and the surrounding skin, with a visible
  blending seam,
* frame-to-frame brightness flicker and positional jitter of the face only,
* a blur + re-quantisation of the face region (resolution mismatch),
* no eye blinks.

Ground-truth face boxes are written to ``<raw>/ground_truth.json`` so the
auto-labeller can be scored against them in tests.

Usage::

    python -m src.data.generate_dummy_data            # writes to data/smoke/raw
    python -m src.data.generate_dummy_data --num-videos 20 --force
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.utils.config import get_paths, load_config
from src.utils.io import get_logger, write_json

log = get_logger(__name__)


@dataclass
class ClipSpec:
    width: int = 320
    height: int = 240
    fps: int = 24
    n_frames: int = 48


def _background(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    c1 = rng.integers(40, 200, size=3)
    c2 = rng.integers(40, 200, size=3)
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg = (c1 * (1 - t) + c2 * t).astype(np.float32)
    bg = np.broadcast_to(bg, (h, w, 3)).copy()
    bg += rng.normal(0, 4, size=bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _draw_face(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    fw: float,
    fh: float,
    skin: tuple[int, int, int],
    hair: tuple[int, int, int],
    eyes_open: bool,
    tilt_deg: float,
) -> None:
    """Draw a frontal cartoon face in place. Centre (cx, cy), half-axes (fw, fh)."""
    c = (int(round(cx)), int(round(cy)))
    ax = (int(round(fw)), int(round(fh)))
    # neck + hair cap first so the face ellipse overlaps them
    cv2.rectangle(canvas, (c[0] - ax[0] // 2, c[1]), (c[0] + ax[0] // 2, c[1] + int(fh * 1.6)), skin, -1)
    cv2.ellipse(canvas, (c[0], c[1] - int(fh * 0.25)), (int(fw * 1.08), int(fh * 0.95)), tilt_deg, 180, 360, hair, -1)
    cv2.ellipse(canvas, c, ax, tilt_deg, 0, 360, skin, -1)

    def p(dx: float, dy: float) -> tuple[int, int]:
        """Face-relative offset (fractions of half-axes) rotated by the tilt."""
        a = math.radians(tilt_deg)
        x, y = dx * fw, dy * fh
        return (int(round(cx + x * math.cos(a) - y * math.sin(a))), int(round(cy + x * math.sin(a) + y * math.cos(a))))

    dark = (30, 30, 30)
    shade = tuple(int(v * 0.72) for v in skin)
    eye_w, eye_h = max(2, int(fw * 0.22)), max(1, int(fh * 0.10))
    for side in (-1, 1):
        # eyebrow
        cv2.line(canvas, p(side * 0.55, -0.42), p(side * 0.15, -0.38), dark, max(2, int(fh * 0.06)))
        # eye socket shading (the dark band Haar features key on)
        cv2.ellipse(canvas, p(side * 0.36, -0.20), (int(eye_w * 1.25), int(eye_h * 1.8)), tilt_deg, 0, 360, shade, -1)
        if eyes_open:
            cv2.ellipse(canvas, p(side * 0.36, -0.20), (eye_w, eye_h), tilt_deg, 0, 360, (235, 235, 235), -1)
            cv2.circle(canvas, p(side * 0.36, -0.20), max(2, int(eye_h * 0.95)), dark, -1)
        else:
            cv2.line(canvas, p(side * 0.36 - 0.2, -0.20), p(side * 0.36 + 0.2, -0.20), dark, 2)
    # nose shadow and nostrils
    cv2.line(canvas, p(0.0, -0.12), p(0.06, 0.18), shade, max(2, int(fw * 0.07)))
    cv2.ellipse(canvas, p(0.0, 0.22), (int(fw * 0.16), int(fh * 0.05)), tilt_deg, 0, 180, shade, -1)
    # mouth
    cv2.ellipse(canvas, p(0.0, 0.50), (int(fw * 0.34), int(fh * 0.09)), tilt_deg, 0, 360, (60, 50, 150), -1)


def _face_box(cx: float, cy: float, fw: float, fh: float, w: int, h: int) -> list[float]:
    """Ground-truth box [x1, y1, x2, y2]: forehead (hairline) to chin."""
    x1, y1 = max(0.0, cx - fw), max(0.0, cy - fh)
    x2, y2 = min(float(w), cx + fw), min(float(h), cy + fh)
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def render_clip(path: Path, is_fake: bool, rng: np.random.Generator, spec: ClipSpec) -> list[list[float]]:
    """Render one clip to ``path`` and return its per-frame ground-truth boxes."""
    w, h = spec.width, spec.height
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), spec.fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open a video writer for {path}")

    bg = _background(rng, w, h)
    skin = tuple(int(v) for v in rng.integers([90, 120, 160], [150, 180, 230]))  # BGR
    hair = tuple(int(v) for v in rng.integers(10, 70, size=3))
    base_fh = h * rng.uniform(0.26, 0.32)
    base_fw = base_fh * 0.78
    cx0 = w * rng.uniform(0.40, 0.60)
    cy0 = h * rng.uniform(0.45, 0.55)
    amp_x, amp_y = w * rng.uniform(0.03, 0.08), h * rng.uniform(0.02, 0.05)
    phase = rng.uniform(0, 2 * math.pi)
    blink_frames = set() if is_fake else {int(f) for f in rng.choice(spec.n_frames, size=3, replace=False)}
    # fakes: the swapped face has a slightly different tone than the neck
    face_skin = tuple(int(np.clip(v + d, 0, 255)) for v, d in zip(skin, rng.integers(-30, 30, size=3))) if is_fake else skin

    boxes: list[list[float]] = []
    for t in range(spec.n_frames):
        s = t / spec.fps
        cx = cx0 + amp_x * math.sin(2 * math.pi * 0.35 * s + phase)
        cy = cy0 + amp_y * math.sin(2 * math.pi * 0.5 * s + phase / 2)
        scale = 1.0 + 0.04 * math.sin(2 * math.pi * 0.25 * s)
        fh, fw = base_fh * scale, base_fw * scale
        tilt = 4.0 * math.sin(2 * math.pi * 0.2 * s + phase)
        if is_fake:  # identity-swap jitter: face drifts independently of the head
            cx += rng.normal(0, 1.2)
            cy += rng.normal(0, 1.2)

        frame = bg.copy()
        _draw_face(frame, cx, cy, fw, fh, skin, hair, t not in blink_frames, tilt)

        if is_fake:
            # Re-render the face with the mismatched tone, degrade it, then blend
            # back with an elliptical mask -> seam, colour and sharpness mismatch.
            face_layer = frame.copy()
            _draw_face(face_layer, cx, cy, fw, fh, face_skin, hair, True, tilt)
            small = cv2.resize(face_layer, (w // 3, h // 3), interpolation=cv2.INTER_AREA)
            face_layer = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            face_layer = np.clip(face_layer.astype(np.int16) + int(rng.normal(0, 8)), 0, 255).astype(np.uint8)
            mask = np.zeros((h, w), np.float32)
            cv2.ellipse(mask, (int(cx), int(cy)), (int(fw * 0.92), int(fh * 0.92)), tilt, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (0, 0), 2.0)[..., None]
            frame = (face_layer * mask + frame * (1 - mask)).astype(np.uint8)

        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        noise = rng.normal(0, 2.5, size=frame.shape)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        writer.write(frame)
        boxes.append(_face_box(cx, cy, fw, fh, w, h))

    writer.release()
    return boxes


def generate_dummy_dataset(raw_dir: Path, num_videos: int, spec: ClipSpec, seed: int = 42, force: bool = False) -> dict:
    """Write ``num_videos`` clips (half real, half fake) under ``raw_dir/{real,fake}``."""
    if num_videos < 2:
        raise ValueError("num_videos must be >= 2 (at least one real and one fake)")
    real_dir, fake_dir = raw_dir / "real", raw_dir / "fake"
    existing = list(real_dir.glob("*.mp4")) + list(fake_dir.glob("*.mp4"))
    if existing and not force:
        log.info("Found %d existing videos in %s - skipping (use --force to regenerate)", len(existing), raw_dir)
        gt_path = raw_dir / "ground_truth.json"
        return {"skipped": True, "num_videos": len(existing), "ground_truth": str(gt_path)}

    for d in (real_dir, fake_dir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.mp4"):
            f.unlink()

    rng = np.random.default_rng(seed)
    n_fake = num_videos // 2
    n_real = num_videos - n_fake
    gt: dict[str, dict] = {}
    for label, n, out_dir in (("real", n_real, real_dir), ("fake", n_fake, fake_dir)):
        for i in range(n):
            path = out_dir / f"synthetic_{label}_{i:03d}.mp4"
            boxes = render_clip(path, is_fake=(label == "fake"), rng=rng, spec=spec)
            gt[path.relative_to(raw_dir).as_posix()] = {"label": label, "width": spec.width, "height": spec.height, "boxes_xyxy": boxes}
            log.info("wrote %s", path.relative_to(raw_dir.parent))

    write_json(raw_dir / "ground_truth.json", gt)
    log.info("Generated %d real + %d fake clips in %s", n_real, n_fake, raw_dir)
    return {"skipped": False, "num_videos": num_videos, "ground_truth": str(raw_dir / "ground_truth.json")}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="raw dir to write into (default: smoke data_root/raw)")
    ap.add_argument("--num-videos", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="overwrite existing synthetic videos")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, smoke_test=True)
    st = cfg["smoke_test"]
    raw_dir = args.out_dir or get_paths(cfg).raw
    spec = ClipSpec(width=st["width"], height=st["height"], fps=st["fps"], n_frames=st["frames_per_clip"])
    generate_dummy_dataset(
        raw_dir=raw_dir,
        num_videos=args.num_videos or st["num_videos"],
        spec=spec,
        seed=args.seed if args.seed is not None else cfg["project"]["seed"],
        force=args.force,
    )


if __name__ == "__main__":
    main()
