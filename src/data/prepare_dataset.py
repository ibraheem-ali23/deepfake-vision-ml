"""Build ``raw/real`` and ``raw/fake`` from a public deepfake dataset.

The pipeline (``extract_frames.py``) expects ``<data_root>/raw/real/*.mp4`` and
``<data_root>/raw/fake/*.mp4``. This script links (or copies) a sample of a
public dataset into that layout:

* **Celeb-DF v2**: ``Celeb-real/`` and ``YouTube-real/`` are real and
  ``Celeb-synthesis/`` is fake. The group is the target identity, so
  ``id0_0000.mp4`` and ``id0_id16_0000.mp4`` share group ``id0``.
* **DFDC**: every ``metadata.json`` (DFDC parts, or the Kaggle
  ``train_sample_videos`` folder) gives the label and, for fakes, the
  ``original`` real video. The group is the original, so a fake always lands
  in the same split as the real video it was made from.
* **folders**: any ``<src>/real`` and ``<src>/fake`` tree; each video is its own group.

Each link is named ``<group>__<stem><ext>``. Setting
``data.split.group_regex: "^(.+?)__"`` makes ``extract_frames.py`` split by
group, so a target identity or source video never crosses train/val/test.
The face swapped into a fake is a second identity and is not grouped.

``--max-per-class`` samples a fixed number of videos per class (seeded), so a
full run fits a free GPU session.

Usage::

    python -m src.data.prepare_dataset --dataset celebdf --src /kaggle/input/celeb-df-v2 --max-per-class 400
    python -m src.data.prepare_dataset --dataset dfdc --src D:/dfdc --max-per-class 300 --mode copy
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

from src.utils.config import get_paths, load_config
from src.utils.io import get_logger, write_json

log = get_logger(__name__)

GROUP_REGEX = r"^(.+?)__"
DATASETS = ("celebdf", "dfdc", "folders")
CELEBDF_DIRS = {"Celeb-real": "real", "YouTube-real": "real", "Celeb-synthesis": "fake"}
_SAFE = re.compile(r"[^A-Za-z0-9_\-]+")
_CELEB_ID = re.compile(r"^(id\d+)_")


def _safe(s: str) -> str:
    return re.sub(r"_{2,}", "_", _SAFE.sub("-", s))  # "__" is reserved as the group separator


def _videos_in(d: Path, exts: Iterable[str]) -> list[Path]:
    exts = {e.lower() for e in exts}
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in exts and p.is_file())


def scan_celebdf(src: Path, exts: Iterable[str]) -> list[dict]:
    out = []
    for name, label in CELEBDF_DIRS.items():
        for d in sorted(p for p in src.rglob(name) if p.is_dir()):
            for v in _videos_in(d, exts):
                m = _CELEB_ID.match(v.stem)
                group = m.group(1) if m else f"yt{v.stem}"  # YouTube-real clips have no identity id
                out.append({"path": v, "label": label, "group": group})
    if not out:
        raise FileNotFoundError(f"No Celeb-DF folders ({', '.join(CELEBDF_DIRS)}) found under {src}")
    return out


def scan_dfdc(src: Path, exts: Iterable[str]) -> list[dict]:
    out = []
    metas = sorted(src.rglob("metadata.json"))
    if not metas:
        raise FileNotFoundError(f"No DFDC metadata.json found under {src}")
    for meta in metas:
        entries = json.loads(meta.read_text(encoding="utf-8"))
        for fname, info in entries.items():
            p = meta.parent / fname
            if not p.is_file():
                continue  # metadata of the test parts lists files that are not shipped
            label = str(info.get("label", "")).lower()
            if label not in ("real", "fake"):
                continue
            original = info.get("original")
            group = Path(original).stem if (label == "fake" and original) else p.stem
            out.append({"path": p, "label": label, "group": group})
    if not out:
        raise FileNotFoundError(f"metadata.json files under {src} reference no existing videos")
    return out


def scan_folders(src: Path, exts: Iterable[str]) -> list[dict]:
    out = [{"path": v, "label": label, "group": v.stem}
           for label in ("real", "fake") if (src / label).is_dir() for v in _videos_in(src / label, exts)]
    if not out:
        raise FileNotFoundError(f"Expected {src}/real and {src}/fake with videos")
    return out


def select(videos: list[dict], max_per_class: int | None, seed: int, balance: bool = True) -> list[dict]:
    """Seeded random sample of at most ``max_per_class`` videos per class. With
    ``balance`` both classes get the same count (Celeb-DF and DFDC have ~5-8x
    more fakes than reals)."""
    by_label: dict[str, list[dict]] = {"real": [], "fake": []}
    for v in sorted(videos, key=lambda x: str(x["path"])):
        by_label[v["label"]].append(v)
    n = {k: len(v) for k, v in by_label.items()}
    cap = min(n.values()) if balance else max(n.values())
    if max_per_class:
        cap = min(cap, int(max_per_class))
    rng = np.random.default_rng(seed)
    chosen = []
    for label in ("real", "fake"):
        items = by_label[label]
        idx = rng.permutation(len(items))[: min(cap, len(items))]
        chosen += [items[i] for i in sorted(idx)]
    return chosen


def _place(src: Path, dst: Path, mode: str) -> str:
    if mode == "symlink":
        try:
            os.symlink(src, dst)
            return "symlink"
        except OSError:  # Windows without developer mode
            mode = "hardlink"
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:  # different drive / read-only source
            pass
    shutil.copy2(src, dst)
    return "copy"


def materialize(videos: list[dict], raw_dir: Path, mode: str = "symlink", force: bool = False) -> dict:
    """Place the selected videos as ``raw/<label>/<group>__<stem><ext>``."""
    existing = [p for lbl in ("real", "fake") if (raw_dir / lbl).is_dir() for p in (raw_dir / lbl).iterdir()]
    if existing and not force:
        raise FileExistsError(f"{raw_dir} already contains {len(existing)} videos; pass --force to replace them")
    for lbl in ("real", "fake"):
        if (raw_dir / lbl).exists():
            shutil.rmtree(raw_dir / lbl)
        (raw_dir / lbl).mkdir(parents=True)
    used: Counter = Counter()
    records, names = [], set()
    for v in videos:
        name = f"{_safe(v['group'])}__{_safe(v['path'].stem)}{v['path'].suffix.lower()}"
        dst = raw_dir / v["label"] / name
        if dst.name in names:  # same stem in two source folders (e.g. different DFDC parts)
            dst = dst.with_name(f"{dst.stem}-{len(names)}{dst.suffix}")
        names.add(dst.name)
        used[_place(v["path"], dst, mode)] += 1
        records.append({"file": f"{v['label']}/{dst.name}", "source": str(v["path"]), "group": v["group"]})
    return {"placed": dict(used), "videos": records}


def prepare(dataset: str, src: Path, raw_dir: Path, max_per_class: int | None, seed: int = 42,
            mode: str = "symlink", balance: bool = True, force: bool = False,
            exts: Iterable[str] = (".mp4", ".avi", ".mov", ".mkv", ".webm")) -> dict:
    scanners = {"celebdf": scan_celebdf, "dfdc": scan_dfdc, "folders": scan_folders}
    if dataset not in scanners:
        raise ValueError(f"dataset must be one of {DATASETS}")
    found = scanners[dataset](Path(src), exts)
    chosen = select(found, max_per_class, seed, balance)
    placed = materialize(chosen, Path(raw_dir), mode, force)
    summary = {
        "dataset": dataset, "source": str(src), "seed": seed, "max_per_class": max_per_class, "balance": balance,
        "available": dict(Counter(v["label"] for v in found)),
        "selected": dict(Counter(v["label"] for v in chosen)),
        "groups": len({v["group"] for v in chosen}),
        "group_regex": GROUP_REGEX,
        **placed,
    }
    write_json(Path(raw_dir) / "prepare_manifest.json", summary)
    log.info("Prepared %s: %s from %s (%d groups, %s) -> %s", dataset, summary["selected"], summary["available"],
             summary["groups"], summary["placed"], raw_dir)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--src", required=True, type=Path, help="dataset root (searched recursively)")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    ap.add_argument("--no-balance", action="store_true", help="keep the natural real/fake ratio")
    ap.add_argument("--force", action="store_true", help="replace videos already in raw/")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    paths = get_paths(cfg)
    s = prepare(args.dataset, args.src, paths.raw, args.max_per_class,
                cfg["project"]["seed"] if args.seed is None else args.seed, args.mode, not args.no_balance,
                args.force, cfg["data"]["video_extensions"])
    print(json.dumps({k: v for k, v in s.items() if k != "videos"}, indent=2))
    if cfg["data"]["split"].get("group_regex") != GROUP_REGEX:
        print(f'\nSet data.split.group_regex: "{GROUP_REGEX}" so splits are made per group.')


if __name__ == "__main__":
    main()
