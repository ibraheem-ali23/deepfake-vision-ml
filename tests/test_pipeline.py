"""Acceptance tests across the pipeline, run on the synthetic smoke project:

* no video appears in more than one split, in ``splits.json`` or in any artefact derived from it;
* output shapes of ``cnn_only``, ``cnn_bilstm`` and ``cnn_bigru`` on real ``(B, T, 3, 224, 224)`` batches;
* Grad-CAM heatmaps are ``(T, 224, 224)`` with values in [0, 1];
* ``DeepfakeAnalyzer`` runs end to end on a synthetic clip with real detector and classifier checkpoints.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.data.dataset import build_dataloaders  # noqa: E402
from src.detection.predictors import build_faster_rcnn, detection_cfg  # noqa: E402
from src.explainability.gradcam import VideoGradCAM, overlay_cam  # noqa: E402
from src.models.architectures import MODEL_NAMES, build_model  # noqa: E402
from src.pipeline.inference import DeepfakeAnalyzer  # noqa: E402
from src.training.train_classifier import effective_config  # noqa: E402
from src.utils.io import read_json  # noqa: E402

SPLITS = ("train", "val", "test")


@pytest.fixture(scope="module")
def project(smoke_project):
    cfg, paths, _ = smoke_project
    return effective_config(cfg, smoke_test=True), paths


@pytest.fixture(scope="module")
def batch(project):
    """One real test batch: (2, 16, 3, 224, 224) normalised face sequences."""
    cfg, paths = project
    torch.manual_seed(0)
    loader = build_dataloaders(cfg, paths, "sequence", num_frames=16, batch_size=2)["test"]
    return next(iter(loader))


def _model(name, cfg, warm_x):
    """Random-init model whose BatchNorm statistics come from one pass over ``warm_x``."""
    torch.manual_seed(0)
    model = build_model(name, cfg)
    with torch.no_grad():
        model.train()(warm_x)
    return model.eval()


# ---------------------------------------------------------------------------
# 1. Leakage
# ---------------------------------------------------------------------------
def test_splits_have_zero_video_overlap(project):
    _, paths = project
    s = read_json(paths.splits)
    ids = {k: set(v) for k, v in s["splits"].items()}
    for a, b in itertools.combinations(SPLITS, 2):
        assert not ids[a] & ids[b], f"{a}/{b} share videos: {ids[a] & ids[b]}"
    assert set().union(*ids.values()) == set(s["videos"]), "every video belongs to exactly one split"
    assert all(s["videos"][v]["split"] == k for k, vs in ids.items() for v in vs)
    for k in SPLITS:  # stratified: both classes in every split
        assert set(s["counts"][k]) == {"real", "fake"}


def test_every_artifact_follows_the_split(project):
    """Frames, face crops and both detection datasets only contain each split's own videos."""
    _, paths = project
    ids = {k: set(v) for k, v in read_json(paths.splits)["splits"].items()}
    found: dict[str, dict[str, set]] = {}
    for k in SPLITS:
        found[k] = {
            "frames": {d.name for d in (paths.frames / k).glob("*/*") if d.is_dir()},
            "faces": {d.name for d in (paths.faces / k).glob("*/*") if d.is_dir()},
            "yolo": {p.name.split("__frame_")[0] for p in (paths.detection_yolo / "images" / k).glob("*.jpg")},
            "coco": {im["video_id"] for im in read_json(paths.detection_coco / "annotations" / f"instances_{k}.json")["images"]},
        }
        for name, vids in found[k].items():
            assert vids and vids <= ids[k], f"{name}/{k} contains videos of another split: {vids - ids[k]}"
    for a, b in itertools.combinations(SPLITS, 2):
        for name in ("frames", "faces", "yolo", "coco"):
            assert not found[a][name] & found[b][name]


# ---------------------------------------------------------------------------
# 2. Model output shapes
# ---------------------------------------------------------------------------
def test_batch_shape(batch):
    assert tuple(batch["x"].shape) == (2, 16, 3, 224, 224) and batch["x"].dtype == torch.float32
    assert tuple(batch["y"].shape) == (2,) and set(batch["y"].tolist()) <= {0, 1}


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_output_shapes(project, batch, name):
    cfg, _ = project
    model = _model(name, cfg, batch["x"])
    with torch.no_grad():
        out = model(batch["x"])
    assert tuple(out["logit"].shape) == (2,) and torch.isfinite(out["logit"]).all()
    if name == "cnn_only":
        assert tuple(out["frame_logits"].shape) == (2, 16)
        torch.testing.assert_close(out["frame_logits"].mean(1), out["logit"])
    else:
        assert tuple(out["attention"].shape) == (2, 16)
        torch.testing.assert_close(out["attention"].sum(1), torch.ones(2))
    feats = model.frame_features(batch["x"])
    assert tuple(feats.shape) == (2, 16, model.encoder.out_dim)


# ---------------------------------------------------------------------------
# 3. Grad-CAM
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_gradcam_dimensions_and_range(project, batch, name):
    cfg, _ = project
    model = _model(name, cfg, batch["x"])
    res = VideoGradCAM(model)(batch["x"][0])
    cams = res.cams
    assert cams.shape == (16, 224, 224) and cams.dtype == np.float32
    assert np.isfinite(cams).all() and cams.min() >= 0.0 and cams.max() <= 1.0
    peaks = cams.reshape(16, -1).max(1)
    assert np.all(np.isclose(peaks, 1.0, atol=1e-5) | (peaks == 0)), "each frame is scaled to [0, 1]"
    assert peaks.max() == pytest.approx(1.0, abs=1e-5), "maps must not be empty"
    assert res.frame_energy.shape == (16,) and (res.frame_energy >= 0).all()
    crop = np.full((224, 224, 3), 128, np.uint8)
    over = overlay_cam(crop, cams[0])
    assert over.shape == (224, 224, 3) and over.dtype == np.uint8


# ---------------------------------------------------------------------------
# 4. End-to-end inference
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def analyzer(project, batch, tmp_path_factory):
    """Real Faster R-CNN and CNN + Bi-LSTM checkpoints (random weights) in a temp folder."""
    cfg, _ = project
    ckpt = tmp_path_factory.mktemp("ckpt")
    f = detection_cfg(cfg, smoke_test=True)["faster_rcnn"]
    torch.manual_seed(0)
    det = build_faster_rcnn(f["arch"], 3, False, f["min_size"], f["max_size"], f["model_kwargs"])
    torch.save({"meta": {"arch": f["arch"], "num_classes": 3, "class_names": ["Real_Face", "Fake_Face"],
                         "min_size": f["min_size"], "max_size": f["max_size"], "model_kwargs": f["model_kwargs"]},
                "state_dict": det.state_dict()}, ckpt / "faster_rcnn_best.pth")
    clf = _model("cnn_bilstm", cfg, batch["x"])
    torch.save({"meta": {"model_name": "cnn_bilstm", "models": cfg["models"], "num_frames": 16, "image_size": 224,
                         "epoch": 1, "monitor": "val_auc", "best_score": 0.5, "threshold": 0.5, "smoke_test": True},
                "state_dict": clf.state_dict()}, ckpt / "classifier_cnn_bilstm_best.pth")
    return DeepfakeAnalyzer(cfg, smoke_test=True, device="cpu", checkpoint_dir=ckpt,
                            output_root=tmp_path_factory.mktemp("analysis"))


def test_analyzer_end_to_end_on_synthetic_clip(project, analyzer):
    _, paths = project
    video = sorted((paths.raw / "fake").glob("*.mp4"))[0]
    cap = cv2.VideoCapture(str(video))
    n_src, w, h = (int(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    res = analyzer.analyze(video, detector="faster_rcnn", classifier="cnn_bilstm")
    assert res.verdict in ("REAL", "FAKE") and 0.0 <= res.prob_fake <= 1.0
    assert res.confidence == pytest.approx(max(res.prob_fake, 1 - res.prob_fake), abs=1e-5)
    assert res.num_frames == len(res.frames) == 16 and res.total_frames == n_src
    idx = [f.frame_index for f in res.frames]
    assert idx == sorted(idx) and 0 <= idx[0] and idx[-1] < n_src
    for f in res.frames:
        x1, y1, x2, y2 = f.box
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert f.attention is not None and np.isfinite(f.influence)
    assert sum(res.face_sources.values()) == 16
    assert len(res.crops) == len(res.gradcam) == len(res.ela) == 16
    assert all(c.shape == (224, 224, 3) for c in res.crops + res.gradcam + res.ela)

    out = Path(res.output_dir)
    saved = read_json(out / "result.json")
    assert saved["verdict"] == res.verdict and len(saved["frames"]) == 16
    df = pd.read_csv(out / "frames.csv")
    assert len(df) == 16 and {"influence", "attention", "cam_energy", "ela_mean", "box_source"} <= set(df.columns)

    cap = cv2.VideoCapture(res.annotated_video)
    n_out = 0
    while cap.read()[0]:
        n_out += 1
    cap.release()
    assert n_out == n_src


def test_analyzer_optional_views_off(project, analyzer):
    _, paths = project
    video = sorted((paths.raw / "real").glob("*.mp4"))[0]
    res = analyzer.analyze(video, "faster_rcnn", "cnn_bilstm", enable_gradcam=False, enable_ela=False, make_video=False)
    assert res.gradcam is None and res.ela is None and res.annotated_video is None and res.regions is None
    assert all(f.cam_energy is None and f.ela_mean is None for f in res.frames)
