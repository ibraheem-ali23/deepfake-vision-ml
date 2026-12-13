"""Centralised configuration loading and path resolution.

Every script loads ``configs/config.yaml`` through :func:`load_config` and gets
filesystem locations from :func:`get_paths`, so no module hard-codes a path.
All paths are :class:`pathlib.Path` objects resolved against the project root,
which keeps the code independent of the current working directory and of
Windows vs POSIX separators.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


def _deep_update(base: dict, updates: Mapping) -> dict:
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    smoke_test: bool = False,
) -> dict:
    """Load the YAML config.

    Args:
        path: Config file; defaults to ``configs/config.yaml``.
        overrides: Nested mapping deep-merged on top of the file.
        smoke_test: Redirect ``paths.data_root`` to ``smoke_test.data_root`` so
            synthetic data never mixes with the real dataset.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    if smoke_test:
        cfg["paths"]["data_root"] = cfg["smoke_test"]["data_root"]
    if overrides:
        _deep_update(cfg, overrides)
    cfg["_meta"] = {"config_path": str(cfg_path.resolve()), "smoke_test": smoke_test}
    return cfg


def _resolve(p: str | Path, base: Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (base / p)


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_root: Path
    raw: Path
    raw_real: Path
    raw_fake: Path
    splits: Path
    frames: Path
    faces: Path
    detection_yolo: Path
    detection_coco: Path
    weights: Path
    face_detector_weights: Path
    checkpoints: Path
    runs: Path
    reports: Path
    figures: Path
    metrics: Path

    def outputs(self, smoke_test: bool) -> tuple[Path, Path, Path]:
        """(checkpoints, metrics, figures) dirs; smoke runs go into a ``smoke``
        sub-folder so they can never overwrite results from real training."""
        sub = "smoke" if smoke_test else ""
        dirs = tuple((d / sub) if sub else d for d in (self.checkpoints, self.metrics, self.figures))
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        return dirs  # type: ignore[return-value]

    def frames_manifest(self) -> Path:
        return self.frames / "manifest.json"

    def faces_manifest(self) -> Path:
        return self.faces / "manifest.json"


def get_paths(cfg: Mapping, root: Path = PROJECT_ROOT) -> ProjectPaths:
    p = cfg["paths"]
    data_root = _resolve(p["data_root"], root)
    raw = _resolve(p["raw"], data_root)
    return ProjectPaths(
        root=root,
        data_root=data_root,
        raw=raw,
        raw_real=raw / "real",
        raw_fake=raw / "fake",
        splits=_resolve(p["splits"], data_root),
        frames=_resolve(p["frames"], data_root),
        faces=_resolve(p["faces"], data_root),
        detection_yolo=_resolve(p["detection_yolo"], data_root),
        detection_coco=_resolve(p["detection_coco"], data_root),
        weights=_resolve(p["weights"], root),
        face_detector_weights=_resolve(p["face_detector_weights"], root),
        checkpoints=_resolve(p.get("checkpoints", "checkpoints"), root),
        runs=_resolve(p.get("runs", "runs"), root),
        reports=_resolve(p["reports"], root),
        figures=_resolve(p["figures"], root),
        metrics=_resolve(p["metrics"], root),
    )


def class_names(cfg: Mapping) -> list[str]:
    """Video-level class names; the list index is the integer label."""
    return list(cfg["data"]["classes"])
