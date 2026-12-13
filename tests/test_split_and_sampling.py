from __future__ import annotations

import pytest

from src.data.extract_frames import _allocate, build_or_load_splits, check_no_leakage, make_splits, sample_frame_indices

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def _videos(n_real: int, n_fake: int, stems=None):
    vids = []
    for label, idx, n in (("real", 0, n_real), ("fake", 1, n_fake)):
        for i in range(n):
            stem = stems[label][i] if stems else f"{label}{i:03d}"
            vids.append({"video_id": f"{label}__{stem}", "label": label, "label_idx": idx, "source": f"{label}/{stem}.mp4", "stem": stem})
    return vids


def test_uniform_sampling_segment_centres():
    assert sample_frame_indices(160, 16) == list(range(5, 160, 10))
    idx = sample_frame_indices(48, 16)
    assert len(idx) == 16 and idx == sorted(idx) and idx[0] >= 0 and idx[-1] <= 47


def test_short_video_repeats_frames():
    idx = sample_frame_indices(5, 16)
    assert len(idx) == 16 and set(idx) == {0, 1, 2, 3, 4}


def test_allocation():
    assert _allocate(6, RATIOS) == {"train": 4, "val": 1, "test": 1}
    assert _allocate(100, RATIOS) == {"train": 70, "val": 15, "test": 15}
    assert _allocate(2, RATIOS)["train"] == 2


def test_split_is_stratified_disjoint_and_deterministic():
    vids = _videos(40, 60)
    a = make_splits(vids, RATIOS, seed=1)
    assert a == make_splits(list(reversed(vids)), RATIOS, seed=1), "split must not depend on input order"
    assert a != make_splits(vids, RATIOS, seed=2)
    for label, n in (("real", 40), ("fake", 60)):
        counts = {s: sum(1 for v in vids if v["label"] == label and a[v["video_id"]] == s) for s in RATIOS}
        assert counts == _allocate(n, RATIOS)
    check_no_leakage(a, vids, None)


def test_group_split_keeps_identities_together():
    stems = {"real": [f"{i:03d}" for i in range(20)], "fake": [f"{i:03d}_{(i + 1) % 20:03d}" for i in range(20)]}
    vids = _videos(20, 20, stems)
    a = make_splits(vids, RATIOS, seed=0, group_regex=r"^(\d{3})")
    check_no_leakage(a, vids, r"^(\d{3})")
    for i in range(20):
        assert a[f"real__{i:03d}"] == a[f"fake__{i:03d}_{(i + 1) % 20:03d}"]


def test_existing_split_is_reused_and_mismatch_raises(tmp_path):
    vids = _videos(6, 6)
    p = tmp_path / "splits.json"
    first = build_or_load_splits(vids, p, RATIOS, seed=0, group_regex=None)
    again = build_or_load_splits(vids, p, RATIOS, seed=999, group_regex=None)
    assert again["splits"] == first["splits"]
    with pytest.raises(RuntimeError, match="force-split"):
        build_or_load_splits(_videos(7, 6), p, RATIOS, seed=0, group_regex=None)
