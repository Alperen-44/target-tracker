"""Face detection (YuNet) + face embedding (SFace), both built into OpenCV.

No extra pip packages: only the two small ONNX model files in ./models.
If they are missing, they are downloaded once from the OpenCV model zoo.
"""
import logging
import urllib.request

import cv2
import numpy as np

from .paths import MODELS_DIR

log = logging.getLogger(__name__)

_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
DETECTOR_FILE = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
_URLS = {
    DETECTOR_FILE: f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    RECOGNIZER_FILE: f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


def ensure_models() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for path, url in _URLS.items():
        if not path.exists() or path.stat().st_size < 100_000:
            log.info(f"Downloading {path.name} ...")
            urllib.request.urlretrieve(url, path)


class FaceEngine:
    """detect() -> face rows, embed() -> L2-normalized 128-d vector."""

    def __init__(self, score_threshold: float = 0.85, detect_width: int = 640):
        ensure_models()
        self.detector = cv2.FaceDetectorYN.create(
            str(DETECTOR_FILE), "", (320, 320), score_threshold, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_FILE), "")
        self.detect_width = detect_width

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return Nx15 array in ORIGINAL frame coordinates:
        [x, y, w, h, 5 landmark (x,y) pairs, score]. Detection runs on a
        downscaled copy for speed."""
        h, w = frame.shape[:2]
        scale = min(1.0, self.detect_width / w)
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame
        sh, sw = small.shape[:2]
        self.detector.setInputSize((sw, sh))
        _, faces = self.detector.detect(small)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        faces = faces.copy()
        faces[:, :14] /= scale
        return faces

    def embed(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, face_row)
        feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9)
