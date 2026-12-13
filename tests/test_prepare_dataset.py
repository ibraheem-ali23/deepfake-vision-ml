"""Dataset preparation for Celeb-DF v2 / DFDC and group-aware (leakage-free) splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.extract_frames import check_no_leakage, discover_videos, make_splits
from src.data.prepare_dataset import GROUP_REGEX, prepare, scan_celebdf, scan_dfdc, select

EXTS = (".mp4",)


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00")
    return p


@pytest.fixture
def celebdf(tmp_path):
    root = tmp_path / "Celeb-DF-v2"
    for i in range(6):
        for k in range(2):
            _touch(root / "Celeb-real" / f"id{i}_{k:04d}.mp4")
            _touch(root / "Celeb-synthesis" / f"id{i}_id{(i + 1) % 6}_{k:04d}.mp4")
            _touch(root / "Celeb-synthesis" / f"id{i}_id{(i + 2) % 6}_{k:04d}.mp4")
    for k in range(3):
        _touch(root / "YouTube-real" / f"{k:05d}.mp4")
    return root


@pytest.fixture
def dfdc(tmp_path):
    root = tmp_path / "dfdc"
    meta = {}
    for part in range(2):
        d = root / f"dfdc_train_part_{part}"
        for r in range(3):
            real = f"real{part}{r}.mp4"
            meta_part = meta.setdefault(part, {})
            meta_part[real] = {"label": "REAL", "split": "train", "original": None}
            _touch(d / real)
            for f in range(3):
                fake = f"fake{part}{r}{f}.mp4"
                meta_part[fake] = {"label": "FAKE", "split": "train", "original": real}
                _touch(d / fake)
        meta[part]["missing.mp4"] = {"label": "FAKE", "original": f"real{part}0.mp4"}  # listed but not shipped
        (d / "metadata.json").write_text(json.dumps(meta[part]), encoding="utf-8")
    return root


def test_celebdf_groups_by_target_identity(celebdf):
    vids = scan_celebdf(celebdf, EXTS)
    assert sum(v["label"] == "real" for v in vids) == 15 and sum(v["label"] == "fake" for v in vids) == 24
    by_name = {v["path"].stem: v["group"] for v in vids}
    assert by_name["id2_0001"] == by_name["id2_id3_0000"] == "id2"
    assert by_name["00001"] == "yt00001"


def test_dfdc_groups_fakes_with_their_original(dfdc):
    vids = scan_dfdc(dfdc, EXTS)
    assert len(vids) == 24  # the listed-but-missing file is skipped
    groups = {v["path"].stem: v["group"] for v in vids}
    assert groups["fake101"] == groups["real10"] == "real10"


def test_select_is_balanced_capped_and_seeded(celebdf):
    vids = scan_celebdf(celebdf, EXTS)
    a = select(vids, 10, seed=1)
    assert sum(v["label"] == "real" for v in a) == sum(v["label"] == "fake" for v in a) == 10
    assert [v["path"] for v in a] == [v["path"] for v in select(vids, 10, seed=1)]
    assert [v["path"] for v in a] != [v["path"] for v in select(vids, 10, seed=2)]
    unbalanced = select(vids, None, seed=1, balance=False)
    assert len(unbalanced) == len(vids)


@pytest.mark.parametrize("dataset", ["celebdf", "dfdc"])
def test_prepared_layout_gives_leakage_free_group_splits(tmp_path, celebdf, dfdc, dataset):
    src = celebdf if dataset == "celebdf" else dfdc
    raw = tmp_path / "data" / "raw"
    s = prepare(dataset, src, raw, max_per_class=None, seed=0, mode="copy", balance=False, exts=EXTS)
    assert (raw / "prepare_manifest.json").is_file() and s["group_regex"] == GROUP_REGEX
    names = [p.name for p in (raw / "fake").iterdir()]
    assert all("__" in n and n.count("__") == 1 for n in names)

    videos = discover_videos(raw, ["real", "fake"], EXTS)
    assign = make_splits(videos, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0, group_regex=GROUP_REGEX)
    check_no_leakage(assign, videos, GROUP_REGEX)  # raises on leakage
    group_splits: dict[str, set] = {}
    for v in videos:
        group_splits.setdefault(v["stem"].split("__")[0], set()).add(assign[v["video_id"]])
    assert all(len(sp) == 1 for sp in group_splits.values())
    assert set(assign.values()) == {"train", "val", "test"}

    with pytest.raises(FileExistsError):
        prepare(dataset, src, raw, None, mode="copy", exts=EXTS)
    prepare(dataset, src, raw, 2, mode="copy", force=True, exts=EXTS)
    assert len(list((raw / "real").iterdir())) == len(list((raw / "fake").iterdir())) == 2
