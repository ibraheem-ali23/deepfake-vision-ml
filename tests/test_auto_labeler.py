from __future__ import annotations

import numpy as np
import pytest

from src.data.auto_labeler import aligned_square_crop, box_iou, fill_missing, select_primary_faces, yolo_line
from src.data.face_detector import FaceDetection
from src.pipeline.run_data_pipeline import evaluate_against_ground_truth, verify_outputs


def test_yolo_line_normalised():
    assert yolo_line(1, np.array([10, 20, 50, 100]), 100, 200) == "1 0.300000 0.300000 0.400000 0.400000"


def test_fill_missing_interpolates_and_extends():
    vals = [None, np.array([0.0, 0.0]), None, np.array([4.0, 8.0]), None]
    filled, mask = fill_missing(vals)
    assert mask == [False, True, False, True, False]
    np.testing.assert_allclose(np.stack(filled), [[0, 0], [0, 0], [2, 4], [4, 8], [4, 8]])


def test_primary_face_ignores_spurious_detection():
    face = lambda x: FaceDetection(np.array([x, 50, x + 60, 110], np.float32), 0.9)  # noqa: E731
    spurious = FaceDetection(np.array([200, 0, 290, 90], np.float32), 0.95)  # bigger, elsewhere, one frame only
    per_frame = [[face(50)], [face(52), spurious], [face(54)], []]
    chosen = select_primary_faces(per_frame, min_side=10)
    assert chosen[1].box[0] == 52 and chosen[3] is None


def test_crop_shape_and_padding():
    img = np.full((100, 100, 3), 255, np.uint8)
    crop = aligned_square_crop(img, np.array([0, 0, 40, 40], np.float32), 224, margin=0.5, angle_deg=10)
    assert crop.shape == (224, 224, 3)
    assert crop[0, 0].sum() == 0  # outside the frame -> zero padding, no stretching


def test_iou():
    a = np.array([0, 0, 10, 10.0])
    assert box_iou(a, a) == pytest.approx(1.0)
    assert box_iou(a, np.array([5, 0, 15, 10.0])) == pytest.approx(1 / 3)


def test_end_to_end_smoke_outputs(smoke_project):
    cfg, paths, stats = smoke_project
    summary = verify_outputs(cfg, paths)
    assert sum(summary["yolo_images"].values()) > 0
    assert stats["frames_total"] == 8 * cfg["data"]["frames_per_video"]


def test_auto_labels_match_ground_truth(smoke_project):
    _, paths, stats = smoke_project
    res = evaluate_against_ground_truth(paths)
    assert stats["detection_rate"] > 0.5, stats
    assert res["mean_iou_all"] > 0.5, res


def test_dataset_shapes(smoke_project):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.data.dataset import FaceSequenceDataset, build_dataloaders

    cfg, paths, _ = smoke_project
    batch = next(iter(build_dataloaders(cfg, paths, mode="sequence", batch_size=2)["train"]))
    assert tuple(batch["x"].shape) == (2, 16, 3, 224, 224)
    ds = FaceSequenceDataset(paths.faces, "val", mode="frame", num_frames=8)
    assert len(ds) == len(ds.videos) * 8 and tuple(ds[0]["x"].shape) == (3, 224, 224)
