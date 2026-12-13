"""PyTorch datasets over the aligned face crops in ``faces/manifest.json``.

``mode="sequence"`` -> one sample per video: ``x`` is ``(T, 3, H, W)``
                       (CNN + Bi-LSTM / Bi-GRU models).
``mode="frame"``    -> one sample per frame: ``x`` is ``(3, H, W)``
                       (frame-level CNN baseline; aggregate per ``video_id``
                       for video-level metrics).

Samples are dicts ``{"x", "y", "video_id"}``; ``y`` is the binary label
(0 = real, 1 = fake) as ``torch.long``; the default collate batches them, so a
sequence batch is ``(B, T, 3, H, W)``. Train-split augmentation is applied to
the whole sequence at once, so all T frames share the same random parameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.extract_frames import sample_frame_indices
from src.data.transforms import build_transforms
from src.utils.config import ProjectPaths
from src.utils.io import imread, read_json
from src.utils.seed import seed_worker

SPLITS = ("train", "val", "test")


def _load_rgb_uint8(path: Path) -> torch.Tensor:
    img = cv2.cvtColor(imread(path), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)  # (3, H, W) uint8


class FaceSequenceDataset(Dataset):
    def __init__(
        self,
        faces_root: Path,
        split: str,
        transform: Callable | None = None,
        mode: str = "sequence",
        num_frames: int | None = None,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if mode not in {"sequence", "frame"}:
            raise ValueError("mode must be 'sequence' or 'frame'")
        manifest_path = Path(faces_root) / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"{manifest_path} not found - run src.data.auto_labeler first")

        self.root = Path(faces_root)
        self.split, self.mode, self.transform = split, mode, transform
        self.videos = [v for v in read_json(manifest_path)["videos"] if v["split"] == split]
        if not self.videos:
            raise RuntimeError(f"No videos for split '{split}' in {manifest_path}")

        # Optional temporal sub-sampling (sequence-length ablation): uniform over the stored frames.
        n_stored = self.videos[0]["num_frames"]
        self.frame_idx = sample_frame_indices(n_stored, num_frames) if num_frames else list(range(n_stored))

        if mode == "frame":
            self.items = [(vi, fi) for vi in range(len(self.videos)) for fi in self.frame_idx]

    def __len__(self) -> int:
        return len(self.videos) if self.mode == "sequence" else len(self.items)

    @property
    def labels(self) -> list[int]:
        if self.mode == "sequence":
            return [v["label_idx"] for v in self.videos]
        return [self.videos[vi]["label_idx"] for vi, _ in self.items]

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights for a weighted loss on imbalanced data."""
        counts = np.bincount(self.labels, minlength=2).astype(np.float64)
        w = counts.sum() / (len(counts) * np.maximum(counts, 1))
        return torch.tensor(w, dtype=torch.float32)

    def __getitem__(self, i: int) -> dict:
        if self.mode == "sequence":
            v = self.videos[i]
            x = torch.stack([_load_rgb_uint8(self.root / v["frames"][k]) for k in self.frame_idx])  # (T,3,H,W)
        else:
            vi, fi = self.items[i]
            v = self.videos[vi]
            x = _load_rgb_uint8(self.root / v["frames"][fi])
        if self.transform is not None:
            x = self.transform(x)  # same random params for every frame of a sequence
        else:
            x = x.float().div_(255.0)
        return {"x": x, "y": torch.tensor(v["label_idx"], dtype=torch.long), "video_id": v["video_id"]}


def build_dataloaders(
    cfg: Mapping,
    paths: ProjectPaths,
    mode: str = "sequence",
    num_frames: int | None = None,
    batch_size: int | None = None,
) -> dict[str, DataLoader]:
    seed = int(cfg["project"]["seed"])
    bs = batch_size or int(cfg["training"]["batch_size"])
    if num_frames is None:
        num_frames = cfg["training"].get("num_frames")
    workers = int(cfg["project"].get("num_workers", 0))
    loaders: dict[str, DataLoader] = {}
    for split in SPLITS:
        ds = FaceSequenceDataset(paths.faces, split, build_transforms(cfg, train=(split == "train")), mode, num_frames)
        g = torch.Generator()
        g.manual_seed(seed)
        loaders[split] = DataLoader(
            ds,
            batch_size=bs,
            shuffle=(split == "train"),
            num_workers=workers,
            worker_init_fn=seed_worker,
            generator=g,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0,
            drop_last=False,
        )
    return loaders
