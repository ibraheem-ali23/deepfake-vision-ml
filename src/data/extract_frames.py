"""Video-level stratified split + uniform frame sampling.

Pipeline
--------
1. Discover videos under ``<raw>/real`` and ``<raw>/fake`` (recursively).
2. Split at the **video level** (optionally group level) *before* touching any
   frame, stratified by class, 70/15/15 by default. The split is written to
   ``<data_root>/splits.json`` and re-used on later runs, so adding a model or
   re-extracting frames can never reshuffle videos across splits.
3. Uniformly sample N frames per video (segment centres) and save them as JPEG
   under ``frames/<split>/<label>/<video_id>/frame_XX.jpg`` together with
   ``frames/manifest.json``.

Usage::

    python -m src.data.extract_frames                 # real data under data/raw
    python -m src.data.extract_frames --smoke-test    # synthetic data under data/smoke/raw
    python -m src.data.extract_frames --force         # re-extract frames (split is kept)
    python -m src.data.extract_frames --force-split   # discard and rebuild splits.json
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import cv2
import numpy as np
from tqdm import tqdm

from src.utils.config import ProjectPaths, class_names, get_paths, load_config
from src.utils.io import get_logger, imwrite, read_json, rel_posix, reset_dir, write_json
from src.utils.seed import set_seed

log = get_logger(__name__)

SPLITS = ("train", "val", "test")
_SAFE_ID = re.compile(r"[^A-Za-z0-9_\-]+")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def make_video_id(label: str, rel_to_class_dir: Path) -> str:
    """Stable, filesystem-safe id unique across classes and nested sub-folders,
    e.g. ``fake/Deepfakes/000_003.mp4`` -> ``fake__Deepfakes__000_003``."""
    parts = [label, *rel_to_class_dir.with_suffix("").parts]
    return "__".join(_SAFE_ID.sub("-", p) for p in parts)


def discover_videos(raw_dir: Path, classes: list[str], extensions: Iterable[str]) -> list[dict]:
    exts = {e.lower() for e in extensions}
    videos: list[dict] = []
    for label_idx, label in enumerate(classes):
        class_dir = raw_dir / label
        if not class_dir.is_dir():
            log.warning("Missing class folder: %s", class_dir)
            continue
        for path in sorted(p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts):
            rel = path.relative_to(class_dir)
            videos.append(
                {
                    "video_id": make_video_id(label, rel),
                    "label": label,
                    "label_idx": label_idx,
                    "source": path.relative_to(raw_dir).as_posix(),
                    "stem": path.stem,
                }
            )
    ids = [v["video_id"] for v in videos]
    dupes = [k for k, c in Counter(ids).items() if c > 1]
    if dupes:
        raise ValueError(f"Duplicate video ids after sanitising names: {dupes[:5]}")
    return videos


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def _allocate(n: int, ratios: Mapping[str, float]) -> dict[str, int]:
    """Split ``n`` units into train/val/test counts. Val and test get at least one
    unit each whenever n >= 3 so every split contains every stratum."""
    if n < 3:
        return {"train": n, "val": 0, "test": 0}
    n_val = max(1, int(round(n * ratios["val"])))
    n_test = max(1, int(round(n * ratios["test"])))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Cannot split {n} units with ratios {dict(ratios)}")
    return {"train": n_train, "val": n_val, "test": n_test}


def _group_key(video: dict, pattern: re.Pattern | None) -> str:
    if pattern is None:
        return video["video_id"]
    m = pattern.search(video["stem"])
    if not m:
        log.warning("group_regex did not match %s; treating it as its own group", video["source"])
        return video["video_id"]
    return m.group(1)


def make_splits(
    videos: list[dict],
    ratios: Mapping[str, float],
    seed: int,
    group_regex: str | None = None,
) -> dict[str, str]:
    """Assign every video to train/val/test. Returns ``{video_id: split}``.

    Units are single videos, or groups of videos sharing an identity when
    ``group_regex`` is set; a unit is never divided between splits. Units are
    stratified by the set of class labels they contain.
    """
    total = sum(ratios[s] for s in SPLITS)
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    pattern = re.compile(group_regex) if group_regex else None
    units: dict[str, list[dict]] = defaultdict(list)
    for v in videos:
        units[_group_key(v, pattern)].append(v)

    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for key, members in units.items():
        strata[tuple(sorted({m["label"] for m in members}))].append(key)

    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    for stratum in sorted(strata):
        keys = sorted(strata[stratum])  # sort first -> independent of filesystem order
        rng.shuffle(keys)
        counts = _allocate(len(keys), ratios)
        if counts["val"] == 0:
            log.warning("Stratum %s has only %d unit(s); all go to train", stratum, len(keys))
        start = 0
        for split in SPLITS:
            for key in keys[start : start + counts[split]]:
                for v in units[key]:
                    assignment[v["video_id"]] = split
            start += counts[split]
    return assignment


def check_no_leakage(assignment: Mapping[str, str], videos: list[dict], group_regex: str | None) -> None:
    """Raise if any group spans more than one split."""
    pattern = re.compile(group_regex) if group_regex else None
    seen: dict[str, set[str]] = defaultdict(set)
    for v in videos:
        seen[_group_key(v, pattern)].add(assignment[v["video_id"]])
    leaks = {k: s for k, s in seen.items() if len(s) > 1}
    if leaks:
        raise RuntimeError(f"Data leakage: groups present in multiple splits: {list(leaks.items())[:5]}")


def build_or_load_splits(
    videos: list[dict],
    splits_path: Path,
    ratios: Mapping[str, float],
    seed: int,
    group_regex: str | None,
    force: bool = False,
) -> dict:
    """Load ``splits.json`` if it matches the current video set, else build it."""
    current_ids = {v["video_id"] for v in videos}
    if splits_path.exists() and not force:
        existing = read_json(splits_path)
        stored_ids = set(existing["videos"])
        if stored_ids == current_ids:
            log.info("Re-using existing split: %s", splits_path)
            return existing
        added, removed = current_ids - stored_ids, stored_ids - current_ids
        raise RuntimeError(
            f"{splits_path} does not match the videos on disk "
            f"(+{len(added)} new, -{len(removed)} missing). Re-run with --force-split to rebuild "
            "it; note this reshuffles videos and invalidates previously trained models."
        )

    assignment = make_splits(videos, ratios, seed, group_regex)
    check_no_leakage(assignment, videos, group_regex)

    by_split: dict[str, list[str]] = {s: [] for s in SPLITS}
    counts: dict[str, dict[str, int]] = {s: {} for s in SPLITS}
    for v in sorted(videos, key=lambda x: x["video_id"]):
        s = assignment[v["video_id"]]
        by_split[s].append(v["video_id"])
        counts[s][v["label"]] = counts[s].get(v["label"], 0) + 1

    splits = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "ratios": {s: ratios[s] for s in SPLITS},
        "group_regex": group_regex,
        "level": "group" if group_regex else "video",
        "counts": counts,
        "splits": by_split,
        "videos": {
            v["video_id"]: {"split": assignment[v["video_id"]], "label": v["label"], "label_idx": v["label_idx"], "source": v["source"]}
            for v in sorted(videos, key=lambda x: x["video_id"])
        },
    }
    write_json(splits_path, splits)
    log.info("Wrote %s  %s", splits_path, {s: len(ids) for s, ids in by_split.items()})
    return splits


# ---------------------------------------------------------------------------
# Frame sampling
# ---------------------------------------------------------------------------
def sample_frame_indices(total_frames: int, n: int) -> list[int]:
    """Indices of ``n`` frames at the centres of ``n`` equal temporal segments.
    Videos shorter than ``n`` frames repeat frames (nearest-neighbour)."""
    if total_frames <= 0:
        raise ValueError("total_frames must be positive")
    idx = np.floor((np.arange(n) + 0.5) * total_frames / n).astype(int)
    return np.clip(idx, 0, total_frames - 1).tolist()


def _count_frames_by_decoding(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def _read_sequential(path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    wanted = set(indices)
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(path))
    i = 0
    last = max(wanted)
    while i <= last and cap.grab():
        if i in wanted:
            ok, frame = cap.retrieve()
            if ok:
                out[i] = frame
        i += 1
    cap.release()
    return out


def read_sampled_frames(path: Path, n: int) -> tuple[list[np.ndarray], list[int], int, float]:
    """Return (frames, indices, total_frames, fps). Seeks when the container's
    frame count is trustworthy; otherwise counts frames by decoding and reads
    sequentially (robust to broken metadata)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"OpenCV cannot open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0

    frames: dict[int, np.ndarray] = {}
    if total > 0:
        indices = sample_frame_indices(total, n)
        for idx in sorted(set(indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                break
            frames[idx] = frame
    cap.release()

    if total <= 0 or len(frames) < len(set(indices)):
        total = _count_frames_by_decoding(path)
        if total == 0:
            raise IOError(f"No decodable frames in {path}")
        indices = sample_frame_indices(total, n)
        frames = _read_sequential(path, indices)
        if len(frames) < len(set(indices)):
            raise IOError(f"Could only decode {len(frames)}/{len(set(indices))} sampled frames from {path}")

    return [frames[i] for i in indices], indices, total, fps


def _downscale(frame: np.ndarray, max_side: int | None) -> np.ndarray:
    if not max_side:
        return frame
    h, w = frame.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return frame
    return cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def extract_all(
    cfg: Mapping,
    paths: ProjectPaths,
    force: bool = False,
    force_split: bool = False,
) -> dict:
    dcfg = cfg["data"]
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=False)
    n = int(dcfg["frames_per_video"])

    videos = discover_videos(paths.raw, class_names(cfg), dcfg["video_extensions"])
    if not videos:
        raise FileNotFoundError(
            f"No videos found under {paths.raw}/<class>/ for classes {class_names(cfg)}. "
            "For a synthetic dataset run: python -m src.data.generate_dummy_data"
        )
    log.info("Discovered %d videos %s", len(videos), dict(Counter(v["label"] for v in videos)))

    splits = build_or_load_splits(videos, paths.splits, dcfg["split"], seed, dcfg["split"].get("group_regex"), force=force_split)

    manifest_path = paths.frames_manifest()
    if force_split or force:
        reset_dir(paths.frames)
    previous: dict[str, dict] = {}
    if manifest_path.exists():
        previous = {r["video_id"]: r for r in read_json(manifest_path)["videos"]}

    records: list[dict] = []
    failures: list[dict] = []
    for v in tqdm(videos, desc="extract frames", unit="video"):
        vid, split = v["video_id"], splits["videos"][v["video_id"]]["split"]
        out_dir = paths.frames / split / v["label"] / vid

        prev = previous.get(vid)
        if prev and prev["split"] == split and prev["num_frames"] == n and all((paths.frames / f).exists() for f in prev["frames"]):
            records.append(prev)
            continue

        try:
            frames, indices, total, fps = read_sampled_frames(paths.raw / v["source"], n)
        except IOError as exc:
            log.error("Skipping %s: %s", v["source"], exc)
            failures.append({"video_id": vid, "source": v["source"], "error": str(exc)})
            continue

        oh, ow = frames[0].shape[:2]
        rel_frames = []
        for k, frame in enumerate(frames):
            frame = _downscale(frame, dcfg.get("max_frame_side"))
            fpath = out_dir / f"frame_{k:02d}.jpg"
            imwrite(fpath, frame, dcfg.get("jpeg_quality", 95))
            rel_frames.append(rel_posix(fpath, paths.frames))
        h, w = frame.shape[:2]

        records.append(
            {
                "video_id": vid,
                "label": v["label"],
                "label_idx": v["label_idx"],
                "split": split,
                "source": v["source"],
                "fps": round(fps, 3),
                "total_frames": total,
                "orig_size_wh": [ow, oh],
                "size_wh": [w, h],
                "num_frames": n,
                "frame_indices": indices,
                "timestamps_sec": [round(i / fps, 3) if fps else None for i in indices],
                "frames": rel_frames,
            }
        )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frames_per_video": n,
        "root": "frames paths are relative to this manifest's folder",
        "counts": {s: dict(Counter(r["label"] for r in records if r["split"] == s)) for s in SPLITS},
        "failures": failures,
        "videos": sorted(records, key=lambda r: (SPLITS.index(r["split"]), r["video_id"])),
    }
    write_json(manifest_path, manifest)
    log.info("Frames: %d videos ok, %d failed -> %s", len(records), len(failures), paths.frames)
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true", help="use the synthetic dataset under smoke_test.data_root")
    ap.add_argument("--frames-per-video", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="re-extract all frames (keeps splits.json)")
    ap.add_argument("--force-split", action="store_true", help="rebuild splits.json (reshuffles videos!)")
    args = ap.parse_args(argv)

    overrides = {"data": {"frames_per_video": args.frames_per_video}} if args.frames_per_video else None
    cfg = load_config(args.config, overrides=overrides, smoke_test=args.smoke_test)
    extract_all(cfg, get_paths(cfg), force=args.force, force_split=args.force_split)


if __name__ == "__main__":
    main()
