"""Filesystem helpers that behave identically on Windows and POSIX.

``cv2.imread`` / ``cv2.imwrite`` fail silently on Windows paths containing
non-ASCII characters, so images go through ``np.fromfile`` + ``cv2.imdecode``
and ``cv2.imencode`` + ``ndarray.tofile`` instead.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers and not logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    return logger


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise IOError(f"Could not decode image: {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray, jpeg_quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Could not encode image: {path}")
    buf.tofile(str(path))


def write_json(path: str | Path, obj: Any) -> None:
    """Atomic JSON write (temp file + replace) so a crash never leaves a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def link_or_copy(src: Path, dst: Path, mode: str = "hardlink") -> None:
    """Place ``src`` at ``dst`` via hardlink (no extra disk on NTFS/ext4), falling
    back to a copy across volumes or on filesystems without hardlinks."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def rel_posix(path: Path, start: Path) -> str:
    """Relative path with forward slashes — portable inside JSON manifests."""
    return Path(os.path.relpath(path, start)).as_posix()


def reset_dir(path: Path) -> None:
    """Delete and recreate a generated-output directory."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
