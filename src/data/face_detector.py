"""Face detector backends with graceful fallback.

Backends, tried in this order when ``backend: auto``:

1. **yunet** - OpenCV's YuNet (ONNX, ~230 KB, 5 facial landmarks). Lightweight
   CNN detector; preferred because landmarks enable eye-level alignment.
2. **ssd**   - OpenCV DNN ResNet-10 SSD (Caffe, ~10 MB).
3. **haar**  - Viola-Jones Haar cascade shipped inside ``opencv-python``;
   always available, no download needed.

Weights for 1 and 2 are looked up in ``paths.face_detector_weights``. When they
are not cached the next backend is used. Fetch them once with::

    python -m src.data.face_detector --download
    python -m src.data.face_detector --list        # show what is available
"""

from __future__ import annotations

import argparse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np

from src.utils.config import get_paths, load_config
from src.utils.io import get_logger

log = get_logger(__name__)

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SSD_PROTO = "deploy.prototxt"
SSD_MODEL = "res10_300x300_ssd_iter_140000.caffemodel"

WEIGHT_URLS = {
    YUNET_FILE: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    SSD_PROTO: "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    SSD_MODEL: "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
}


@dataclass
class FaceDetection:
    box: np.ndarray                    # [x1, y1, x2, y2] float32, pixel coords
    score: float
    landmarks: np.ndarray | None = None  # (5, 2): right eye, left eye, nose, mouth R, mouth L

    @property
    def area(self) -> float:
        return float(max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1]))


class FaceDetector:
    name = "base"
    provides_landmarks = False

    def detect(self, img_bgr: np.ndarray) -> list[FaceDetection]:  # pragma: no cover - interface
        raise NotImplementedError


class YuNetDetector(FaceDetector):
    name = "yunet"
    provides_landmarks = True

    def __init__(self, model_path: Path, score_threshold: float = 0.6, nms_threshold: float = 0.3):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("cv2.FaceDetectorYN requires opencv-python >= 4.5.4")
        self._net = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold, nms_threshold, 5000)

    def detect(self, img_bgr: np.ndarray) -> list[FaceDetection]:
        h, w = img_bgr.shape[:2]
        self._net.setInputSize((w, h))
        _, faces = self._net.detect(img_bgr)
        out: list[FaceDetection] = []
        if faces is None:
            return out
        for f in faces:
            x, y, bw, bh = f[:4]
            out.append(
                FaceDetection(
                    box=np.array([x, y, x + bw, y + bh], np.float32),
                    score=float(f[14]),
                    landmarks=np.asarray(f[4:14], np.float32).reshape(5, 2),
                )
            )
        return out


class SSDDetector(FaceDetector):
    name = "ssd"

    def __init__(self, proto: Path, model: Path, score_threshold: float = 0.6):
        self._net = cv2.dnn.readNetFromCaffe(str(proto), str(model))
        self._thr = score_threshold

    def detect(self, img_bgr: np.ndarray) -> list[FaceDetection]:
        h, w = img_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(img_bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        self._net.setInput(blob)
        dets = self._net.forward()[0, 0]
        out: list[FaceDetection] = []
        for d in dets:
            score = float(d[2])
            if score < self._thr:
                continue
            box = np.clip(d[3:7] * np.array([w, h, w, h]), 0, [w, h, w, h]).astype(np.float32)
            if box[2] > box[0] and box[3] > box[1]:
                out.append(FaceDetection(box=box, score=score))
        return out


class HaarDetector(FaceDetector):
    name = "haar"

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5):
        # OpenCV 5 moved Haar cascades out of the main module (contrib: cv2.xobjdetect)
        cascade_cls = getattr(cv2, "CascadeClassifier", None) or getattr(getattr(cv2, "xobjdetect", None), "CascadeClassifier", None)
        if cascade_cls is None:
            raise RuntimeError(
                f"OpenCV {cv2.__version__} has no CascadeClassifier. Install 'opencv-python<5' "
                "or cache YuNet/SSD weights with: python -m src.data.face_detector --download"
            )
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._cascade = cascade_cls(str(path))
        if self._cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        self._sf, self._mn = scale_factor, min_neighbors

    def detect(self, img_bgr: np.ndarray) -> list[FaceDetection]:
        gray = cv2.equalizeHist(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
        min_side = max(20, int(0.05 * min(gray.shape)))
        rects, _, weights = self._cascade.detectMultiScale3(
            gray, scaleFactor=self._sf, minNeighbors=self._mn, minSize=(min_side, min_side), outputRejectLevels=True
        )
        out: list[FaceDetection] = []
        for (x, y, w, h), wt in zip(rects, np.ravel(weights) if len(rects) else []):
            # levelWeights are unbounded; squash to (0, 1) so they rank like probabilities
            out.append(FaceDetection(box=np.array([x, y, x + w, y + h], np.float32), score=float(1 / (1 + np.exp(-wt)))))
        return out


def available_backends(weights_dir: Path) -> dict[str, bool]:
    return {
        "yunet": (weights_dir / YUNET_FILE).is_file() and hasattr(cv2, "FaceDetectorYN"),
        "ssd": (weights_dir / SSD_PROTO).is_file() and (weights_dir / SSD_MODEL).is_file(),
        "haar": True,
    }


def build_face_detector(fd_cfg: Mapping, weights_dir: Path) -> FaceDetector:
    """Instantiate the configured backend, falling back down the chain when
    weights are missing or the backend fails to initialise."""
    requested = fd_cfg.get("backend", "auto")
    order = ["yunet", "ssd", "haar"] if requested == "auto" else [requested, "haar"]
    avail = available_backends(weights_dir)
    thr = float(fd_cfg.get("min_confidence", 0.6))

    for name in order:
        if not avail.get(name, False):
            if name == requested:
                log.warning("Backend '%s' weights not found in %s; falling back", name, weights_dir)
            continue
        try:
            if name == "yunet":
                det: FaceDetector = YuNetDetector(weights_dir / YUNET_FILE, score_threshold=thr)
            elif name == "ssd":
                det = SSDDetector(weights_dir / SSD_PROTO, weights_dir / SSD_MODEL, score_threshold=thr)
            else:
                det = HaarDetector(fd_cfg.get("haar_scale_factor", 1.1), fd_cfg.get("haar_min_neighbors", 5))
        except (cv2.error, RuntimeError) as exc:
            log.warning("Could not initialise '%s' (%s); falling back", name, exc)
            continue
        log.info("Face detector backend: %s", det.name)
        return det
    raise RuntimeError("No face detector backend could be initialised")


def download_weights(weights_dir: Path) -> None:
    weights_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in WEIGHT_URLS.items():
        dst = weights_dir / fname
        if dst.is_file():
            log.info("cached: %s", dst)
            continue
        log.info("downloading %s", url)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--download", action="store_true", help="download YuNet + SSD weights")
    ap.add_argument("--list", action="store_true", help="list available backends")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    wdir = get_paths(cfg).face_detector_weights
    if args.download:
        download_weights(wdir)
    if args.list or not args.download:
        for name, ok in available_backends(wdir).items():
            print(f"{name:6s} {'available' if ok else 'missing weights'}")


if __name__ == "__main__":
    main()
