"""Phase 4: Grad-CAM, the unified DeepfakeAnalyzer and the Streamlit app."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.detection.evaluation import Detection  # noqa: E402
from src.explainability.gradcam import (  # noqa: E402
    REGIONS,
    VideoGradCAM,
    face_region_map,
    final_conv_block,
    overlay_cam,
    region_attribution,
)
from src.models.architectures import MODEL_NAMES, build_model  # noqa: E402
from src.pipeline.inference import DeepfakeAnalyzer, classify_clip, locate_faces  # noqa: E402
from src.training.train_classifier import effective_config  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.io import read_json  # noqa: E402

T = 4


@pytest.fixture(scope="module")
def cfg():
    return effective_config(load_config(smoke_test=True), smoke_test=True)


def _clip(seed=0, t=T, size=64):
    return torch.randn(t, 3, size, size, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_gradcam_maps(cfg, name):
    torch.manual_seed(0)
    model = build_model(name, cfg)
    with torch.no_grad():  # populate BatchNorm statistics (random init) before evaluating
        model.train()(_clip(seed=1).unsqueeze(0))
    model.eval().encoder.set_trainable_blocks(0)  # frozen backbone: CAM must still work
    res = VideoGradCAM(model)(_clip())
    assert res.cams.shape == (T, 64, 64) and res.frame_energy.shape == (T,)
    assert res.cams.min() >= 0 and np.allclose(res.cams.reshape(T, -1).max(1)[res.frame_energy > 0], 1.0, atol=1e-5)
    assert res.target in ("fake", "real") and 0 <= res.prob_fake <= 1
    assert not final_conv_block(model)._forward_hooks, "hook must be removed"
    fake = VideoGradCAM(model)(_clip(), target="fake").cams
    real = VideoGradCAM(model)(_clip(), target="real").cams
    assert not np.allclose(fake, real), "explaining FAKE vs REAL must give different maps"


def test_overlay_keeps_unattended_pixels():
    img = np.full((32, 32, 3), 100, np.uint8)
    cam = np.zeros((32, 32), np.float32)
    cam[:8, :8] = 1.0
    out = overlay_cam(img, cam)
    assert out.shape == img.shape and (out[20:, 20:] == 100).all() and (out[:4, :4] != 100).any()


def test_region_template_partitions_the_crop():
    m = face_region_map(224, 0.3)
    assert set(np.unique(m)) == set(range(len(REGIONS)))
    cams = np.random.default_rng(0).random((3, 224, 224)).astype(np.float32)
    shares = region_attribution(cams, m)
    assert abs(sum(v["share"] for v in shares.values()) - 1) < 1e-3
    assert abs(sum(v["area"] for v in shares.values()) - 1) < 1e-3


def test_classify_clip_scores(cfg):
    torch.manual_seed(0)
    for name in MODEL_NAMES:
        model = build_model(name, cfg).eval()
        s = classify_clip(model, _clip())
        assert len(s["influence"]) == T and 0 < s["prob_fake"] < 1
        with torch.no_grad():
            assert abs(float(model(_clip().unsqueeze(0))["logit"][0]) - s["logit"]) < 1e-4
        if name == "cnn_only":  # video logit = mean of the frame logits
            fl = np.log(np.array(s["frame_fake_prob"]) / (1 - np.array(s["frame_fake_prob"])))
            assert abs(fl.mean() - s["logit"]) < 1e-4 and s["attention"] is None
        else:
            assert abs(sum(s["attention"]) - 1) < 1e-5 and s["frame_fake_prob"] is None


class _FakeFaceDetector:
    """Stands in for the classical face detector."""

    def __init__(self, box):
        from src.data.face_detector import FaceDetection

        self.box, self.cls = np.array(box, np.float32), FaceDetection

    def detect(self, _img):
        return [self.cls(self.box.copy(), 0.9)]


def test_locate_faces_detector_interpolation_and_fallbacks(cfg):
    frames = [np.zeros((240, 320, 3), np.uint8) for _ in range(5)]
    box = np.array([100, 60, 200, 180], np.float32)
    names = {0: "Real_Face", 1: "Fake_Face"}
    calls = iter(range(100))

    def detector(_img):  # misses frame 2, low-confidence clutter elsewhere
        i = next(calls)
        dets = [Detection(np.array([0, 0, 30, 30], np.float32), 0, 0.1)]
        return dets if i == 2 else dets + [Detection(box + i, 1, 0.9)]

    out = locate_faces(frames, detector, 0.5, cfg["face_detection"], None, names)
    assert out["used"] == "detector" and out["sources"][2] == "interpolated"
    assert out["classes"][0] == "Fake_Face" and out["classes"][2] is None
    np.testing.assert_allclose(out["boxes"][2], box + 2, atol=1e-4)  # linear interpolation of frames 1 and 3

    nothing = lambda _img: []  # noqa: E731
    fb = locate_faces(frames, nothing, 0.5, cfg["face_detection"], lambda: _FakeFaceDetector(box), names)
    assert fb["used"] == "face_detector" and set(fb["sources"]) == {"face_detector"}
    cp = locate_faces(frames, nothing, 0.5, cfg["face_detection"], None, names)
    assert cp["used"] == "center_prior" and len(cp["boxes"]) == 5


def test_analyzer_end_to_end(cfg, smoke_project, tmp_path):
    """Full analyze() on a synthetic video with a random-init classifier checkpoint
    and a scripted detector (no training needed)."""
    _, paths, _ = smoke_project
    video = sorted(paths.raw.rglob("*.mp4"))[0]
    torch.manual_seed(0)
    model = build_model("cnn_bigru", cfg)
    meta = {"model_name": "cnn_bigru", "models": cfg["models"], "num_frames": 8, "image_size": 224, "epoch": 1,
            "monitor": "val_auc", "best_score": 0.5, "threshold": 0.5, "smoke_test": True}
    torch.save({"meta": meta, "state_dict": model.state_dict()}, tmp_path / "classifier_cnn_bigru_best.pth")

    analyzer = DeepfakeAnalyzer(cfg, smoke_test=True, device="cpu", checkpoint_dir=tmp_path, output_root=tmp_path / "out")
    analyzer._detectors["yolo"] = lambda img: [Detection(np.array([80, 40, 240, 200], np.float32), 1, 0.95)]
    steps = []
    res = analyzer.analyze(video, "yolo", "cnn_bigru", progress=lambda f, m: steps.append(f))

    assert res.verdict in ("REAL", "FAKE") and len(res.frames) == 8 and res.face_sources == {"detector": 8}
    assert abs(res.confidence - (res.prob_fake if res.verdict == "FAKE" else 1 - res.prob_fake)) < 1e-6
    assert len(res.crops) == len(res.gradcam) == len(res.ela) == 8 and res.crops[0].shape == (224, 224, 3)
    assert res.frames[0].det_class == "Fake_Face" and res.frames[0].attention is not None
    assert steps == sorted(steps) and steps[-1] == 1.0
    out = Path(res.output_dir)
    assert read_json(out / "result.json")["verdict"] == res.verdict
    assert len((out / "frames.csv").read_text().strip().splitlines()) == 9

    cap = cv2.VideoCapture(res.annotated_video)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT))


def test_streamlit_app_starts():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
