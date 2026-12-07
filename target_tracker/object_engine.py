"""Appearance 'fingerprint' for any object (cup, phone, bag, cat ...).

Vector = what it looks like (MobileNetV2 output, OpenCV DNN) + its colors (HSV histogram).
Calibrated: the same object scores >= 0.71, different objects <= 0.48.
Two identical-looking objects (same model, same color) cannot be told apart.
"""
import logging
import urllib.request

import cv2
import numpy as np

from .paths import MODELS_DIR

log = logging.getLogger(__name__)

MODEL_FILE = MODELS_DIR / "image_classification_mobilenetv2_2022apr.onnx"
MODEL_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "image_classification_mobilenet/image_classification_mobilenetv2_2022apr.onnx")
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
W_SHAPE, W_COLOR = 0.75, 0.66


class ObjectEngine:
    def __init__(self):
        if not MODEL_FILE.exists() or MODEL_FILE.stat().st_size < 1_000_000:
            MODELS_DIR.mkdir(exist_ok=True)
            log.info(f"Downloading {MODEL_FILE.name} ...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        self.net = cv2.dnn.readNet(str(MODEL_FILE))

    @staticmethod
    def crop(frame, box, margin: float = 0.05):
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box
        mx, my = (x2 - x1) * margin, (y2 - y1) * margin
        x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
        x2, y2 = int(min(W, x2 + mx)), int(min(H, y2 + my))
        return frame[y1:y2, x1:x2]

    def _shape(self, bgr) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        self.net.setInput(((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None].copy())
        f = self.net.forward().flatten()
        return f / (np.linalg.norm(f) + 1e-9)

    @staticmethod
    def _color(bgr) -> np.ndarray:
        hsv = cv2.cvtColor(cv2.resize(bgr, (96, 96)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        h = np.sqrt(h / (h.sum() + 1e-9))
        return h / (np.linalg.norm(h) + 1e-9)

    def embed(self, frame, box) -> np.ndarray | None:
        c = self.crop(frame, box)
        if c.shape[0] < 16 or c.shape[1] < 16:
            return None
        v = np.concatenate([W_SHAPE * self._shape(c), W_COLOR * self._color(c)]).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    @staticmethod
    def sharpness(frame, box) -> float:
        c = ObjectEngine.crop(frame, box, 0)
        if c.size == 0:
            return 0.0
        g = cv2.cvtColor(cv2.resize(c, (128, 128)), cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(g, cv2.CV_64F).var())
