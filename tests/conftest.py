from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.auto_labeler import run_auto_labeling  # noqa: E402
from src.data.extract_frames import extract_all  # noqa: E402
from src.data.generate_dummy_data import ClipSpec, generate_dummy_dataset  # noqa: E402
from src.utils.config import get_paths, load_config  # noqa: E402


@pytest.fixture(scope="session")
def smoke_project(tmp_path_factory):
    """A complete Phase 1 run on 8 tiny synthetic videos in an isolated temp dir
    (the temp path contains a space to catch Windows quoting bugs)."""
    data_root = tmp_path_factory.mktemp("smoke data")
    cfg = load_config(overrides={"paths": {"data_root": str(data_root)}})
    paths = get_paths(cfg)
    generate_dummy_dataset(paths.raw, num_videos=8, spec=ClipSpec(n_frames=24), seed=0)
    extract_all(cfg, paths)
    stats = run_auto_labeling(cfg, paths)
    return cfg, paths, stats
