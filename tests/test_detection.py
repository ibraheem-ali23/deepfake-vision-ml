from __future__ import annotations

import numpy as np
import pytest

from src.data.forensics import error_level_analysis, forensic_energy, srm_residual, to_display
from src.detection.evaluation import Detection, draw_detections, evaluate_detector, iou_matrix
from src.utils.io import imwrite, write_json


# ---------------------------------------------------------------------------
# Forensics
# ---------------------------------------------------------------------------
def test_ela_and_srm_shapes_and_flat_image():
    flat = np.full((64, 64, 3), 128, np.uint8)
    assert error_level_analysis(flat).shape == (64, 64, 3)
    assert np.allclose(srm_residual(flat), 0.0)  # high-pass of a constant image is zero
    noisy = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    e = forensic_energy(noisy)
    assert e["ela_mean"] > 0 and e["srm_rms"] > 0
    assert to_display(srm_residual(noisy)).dtype == np.uint8


def test_srm_truncation_and_unknown_kernel():
    img = np.random.default_rng(1).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    assert np.abs(srm_residual(img, truncate=2.0)).max() <= 2.0
    with pytest.raises(ValueError):
        srm_residual(img, kernel="nope")


# ---------------------------------------------------------------------------
# Shared detection evaluator
# ---------------------------------------------------------------------------
@pytest.fixture()
def tiny_coco(tmp_path):
    img_dir = tmp_path / "images"
    boxes = {1: ([10, 10, 40, 50], 1), 2: ([20, 15, 30, 30], 2)}  # xywh, category_id
    images, anns = [], []
    for i, (bbox, cat) in boxes.items():
        imwrite(img_dir / f"im{i}.jpg", np.zeros((100, 120, 3), np.uint8))
        images.append({"id": i, "file_name": f"im{i}.jpg", "width": 120, "height": 100})
        anns.append({"id": i, "image_id": i, "category_id": cat, "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0})
    coco = {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "Real_Face"}, {"id": 2, "name": "Fake_Face"}]}
    write_json(tmp_path / "gt.json", coco)
    gt = {i: (np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]], np.float32), c - 1) for i, (b, c) in boxes.items()}
    return tmp_path / "gt.json", img_dir, gt


def _oracle(gt, shift=0.0, flip_class=False):
    # images are all-black, so identify them by call order
    order = iter(sorted(gt))

    def predict(_img):
        box, cls = gt[next(order)]
        return [Detection(box + shift, 1 - cls if flip_class else cls, 0.9)]
    return predict


def test_perfect_predictions(tiny_coco):
    coco_json, img_dir, gt = tiny_coco
    m, dets = evaluate_detector(_oracle(gt), coco_json, img_dir, warmup=0)
    assert m["map50"] == pytest.approx(1.0) and m["map50_95"] == pytest.approx(1.0)
    assert (m["precision"], m["recall"], m["mean_iou"]) == (1.0, 1.0, 1.0)
    assert m["fps"] > 0 and len(dets) == 2


def test_wrong_class_is_a_false_positive(tiny_coco):
    coco_json, img_dir, gt = tiny_coco
    m, _ = evaluate_detector(_oracle(gt, flip_class=True), coco_json, img_dir, warmup=0)
    assert m["map50"] == 0.0 and m["precision"] == 0.0 and m["recall"] == 0.0 and m["fp"] == 2


def test_no_predictions(tiny_coco):
    coco_json, img_dir, _ = tiny_coco
    m, _ = evaluate_detector(lambda img: [], coco_json, img_dir, warmup=0)
    assert m["map50"] == 0.0 and m["recall"] == 0.0 and m["fn"] == 2


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]], atol=1e-6)


def test_draw_detections_keeps_shape():
    img = np.zeros((80, 100, 3), np.uint8)
    out = draw_detections(img, [Detection(np.array([10, 10, 60, 70], np.float32), 1, 0.87)], {0: "Real_Face", 1: "Fake_Face"},
                          gt=[(np.array([12, 12, 58, 66], np.float32), 1)])
    assert out.shape == img.shape and out.any() and not img.any()


# ---------------------------------------------------------------------------
# Faster R-CNN data path
# ---------------------------------------------------------------------------
def test_hflip_moves_boxes_correctly(tiny_coco):
    torch = pytest.importorskip("torch")
    from src.detection.train_faster_rcnn import CocoDetectionDataset

    coco_json, img_dir, _ = tiny_coco
    plain = CocoDetectionDataset(coco_json, img_dir, train=False)[0][1]["boxes"]
    flipped = CocoDetectionDataset(coco_json, img_dir, train=True, hflip_p=1.0)[0][1]["boxes"]
    w = 120
    expected = torch.stack([w - plain[:, 2], plain[:, 1], w - plain[:, 0], plain[:, 3]], dim=1)
    assert torch.allclose(flipped, expected)
    assert (flipped[:, 2] > flipped[:, 0]).all()


def test_smoke_overrides():
    from src.detection.predictors import detection_cfg
    from src.utils.config import load_config

    cfg = load_config(smoke_test=True)
    d = detection_cfg(cfg, smoke_test=True)
    assert d["device"] == "cpu" and d["yolo"]["epochs"] == 1 and d["faster_rcnn"]["pretrained"] is False
    assert d["yolo"]["model"].endswith(".yaml")  # random init -> no weight download
    full = detection_cfg(cfg, smoke_test=False)
    assert "device" not in full and full["faster_rcnn"]["model_kwargs"] == {}
