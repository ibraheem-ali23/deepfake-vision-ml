"""Phase 1 data pipeline, end to end.

    python -m src.pipeline.run_data_pipeline --smoke-test   # synthetic data, CPU, ~1 min
    python -m src.pipeline.run_data_pipeline                # real data in data/raw

Steps: [smoke only] generate synthetic videos -> video-level split + frame
extraction -> auto-labelling (face crops, YOLO, COCO) -> integrity checks ->
[if available] ground-truth box IoU and a DataLoader batch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from src.data.auto_labeler import box_iou, run_auto_labeling
from src.data.extract_frames import SPLITS, extract_all
from src.data.generate_dummy_data import ClipSpec, generate_dummy_dataset
from src.utils.config import ProjectPaths, get_paths, load_config
from src.utils.io import get_logger, read_json, write_json

log = get_logger(__name__)


def verify_outputs(cfg: Mapping, paths: ProjectPaths) -> dict:
    """Structural checks on every Phase 1 artefact. Raises AssertionError on failure."""
    splits = read_json(paths.splits)
    frames = read_json(paths.frames_manifest())
    faces = read_json(paths.faces_manifest())
    n = int(cfg["data"]["frames_per_video"])
    crop = int(cfg["face_detection"]["crop_size"])

    # 1. no video in two splits, every split has both classes
    seen: dict[str, str] = {}
    for s in SPLITS:
        for vid in splits["splits"][s]:
            assert vid not in seen, f"{vid} in both {seen[vid]} and {s}"
            seen[vid] = s
    for s in SPLITS:
        labels = {splits["videos"][v]["label"] for v in splits["splits"][s]}
        assert labels == set(cfg["data"]["classes"]), f"split {s} is missing a class: {labels}"

    # 2. frames + crops agree with the split and have the right shape
    from src.utils.io import imread

    for rec in frames["videos"]:
        assert rec["split"] == splits["videos"][rec["video_id"]]["split"]
        assert len(rec["frames"]) == n and all((paths.frames / f).exists() for f in rec["frames"])
    for rec in faces["videos"]:
        assert rec["split"] == splits["videos"][rec["video_id"]]["split"]
        assert len(rec["frames"]) == n
        img = imread(paths.faces / rec["frames"][0])
        assert img.shape == (crop, crop, 3), img.shape

    # 3. YOLO: every image has a label file with valid normalised rows; no video crosses splits
    yolo_counts = {}
    for s in SPLITS:
        imgs = sorted((paths.detection_yolo / "images" / s).glob("*.jpg"))
        for img in imgs:
            lbl = paths.detection_yolo / "labels" / s / (img.stem + ".txt")
            assert lbl.exists(), f"missing label for {img}"
            for line in lbl.read_text(encoding="utf-8").strip().splitlines():
                cls, *xywh = line.split()
                assert cls in {"0", "1"} and len(xywh) == 4
                assert all(0.0 <= float(v) <= 1.0 for v in xywh)
            vid = img.stem.rsplit("__frame_", 1)[0]
            assert splits["videos"][vid]["split"] == s, f"{img.name} is in {s} but its video is not"
        yolo_counts[s] = len(imgs)
    data_yaml = yaml.safe_load((paths.detection_yolo / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["nc"] == 2 and Path(data_yaml["path"]).is_dir()

    # 4. COCO: ids consistent, files exist, same image set as YOLO
    coco_counts = {}
    for s in SPLITS:
        c = read_json(paths.detection_coco / "annotations" / f"instances_{s}.json")
        img_ids = {im["id"] for im in c["images"]}
        assert {a["image_id"] for a in c["annotations"]} <= img_ids
        assert {a["category_id"] for a in c["annotations"]} <= {cat["id"] for cat in c["categories"]}
        for im in c["images"]:
            assert (paths.detection_coco / "images" / s / im["file_name"]).exists()
        yolo_names = {p.name for p in (paths.detection_yolo / "images" / s).glob("*.jpg")}
        assert {im["file_name"] for im in c["images"]} == yolo_names, f"YOLO/COCO image sets differ in {s}"
        coco_counts[s] = {"images": len(c["images"]), "annotations": len(c["annotations"])}

    return {"yolo_images": yolo_counts, "coco": coco_counts}


def evaluate_against_ground_truth(paths: ProjectPaths) -> dict | None:
    """Mean IoU of auto-labelled boxes vs. synthetic ground truth (smoke data only)."""
    gt_path = paths.raw / "ground_truth.json"
    if not gt_path.exists():
        return None
    gt = read_json(gt_path)
    frames = {r["video_id"]: r for r in read_json(paths.frames_manifest())["videos"]}
    ious, ious_detected = [], []
    for rec in read_json(paths.faces_manifest())["videos"]:
        fr = frames[rec["video_id"]]
        g = gt[fr["source"]]
        sx, sy = fr["size_wh"][0] / g["width"], fr["size_wh"][1] / g["height"]
        for k, (box, src) in enumerate(zip(rec["boxes_xyxy"], rec["box_sources"])):
            gb = np.array(g["boxes_xyxy"][fr["frame_indices"][k]]) * [sx, sy, sx, sy]
            iou = box_iou(np.array(box), gb)
            ious.append(iou)
            if src == "detected":
                ious_detected.append(iou)
    return {
        "mean_iou_all": round(float(np.mean(ious)), 4),
        "mean_iou_detected": round(float(np.mean(ious_detected)), 4) if ious_detected else None,
        "frac_iou_ge_0.5": round(float(np.mean(np.array(ious) >= 0.5)), 4),
    }


def try_dataloader(cfg: Mapping, paths: ProjectPaths) -> dict | None:
    try:
        from src.data.dataset import build_dataloaders
    except ImportError as exc:
        log.warning("Skipping DataLoader check (%s)", exc)
        return None
    out = {}
    for mode in ("sequence", "frame"):
        loaders = build_dataloaders(cfg, paths, mode=mode, batch_size=4)
        batch = next(iter(loaders["train"]))
        out[mode] = {"x": list(batch["x"].shape), "y": batch["y"].tolist(), "sizes": {s: len(l.dataset) for s, l in loaders.items()}}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--force", action="store_true", help="regenerate synthetic videos and re-extract frames")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, smoke_test=args.smoke_test)
    paths = get_paths(cfg)
    log.info("data_root = %s", paths.data_root)

    if args.smoke_test:
        st = cfg["smoke_test"]
        spec = ClipSpec(width=st["width"], height=st["height"], fps=st["fps"], n_frames=st["frames_per_clip"])
        res = generate_dummy_dataset(paths.raw, st["num_videos"], spec, cfg["project"]["seed"], force=args.force)
        # regenerated videos invalidate any earlier split of the old ones
        force_split = not res["skipped"]
    else:
        force_split = False

    extract_all(cfg, paths, force=args.force, force_split=force_split)
    label_stats = run_auto_labeling(cfg, paths)
    report = {
        "smoke_test": args.smoke_test,
        "auto_labeling": label_stats,
        "integrity": verify_outputs(cfg, paths),
        "ground_truth_iou": evaluate_against_ground_truth(paths),
        "dataloader": try_dataloader(cfg, paths),
    }
    out = paths.outputs(args.smoke_test)[1] / ("phase1_smoke_report.json" if args.smoke_test else "phase1_data_report.json")
    write_json(out, report)
    print(json.dumps(report, indent=2))
    log.info("Phase 1 verification PASSED -> %s", out)


if __name__ == "__main__":
    main()
