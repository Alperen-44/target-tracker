"""Keeps the BEST face photo of every person, not just the first one.

Each time a person is recognized, the face is scored on:
  sharpness (Laplacian variance), size, frontal pose (nose vs. eyes),
  lighting (mean brightness) and detector confidence.
If the new face is clearly better than the stored one, the photo is replaced.
Photos are rotated so the eyes are level, then cropped square.
"""
import json
import logging
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

PHOTO_SIZE = 256
IMPROVE_BY = 1.10   # new photo must be 10% better to replace the old one


def face_quality(frame: np.ndarray, face: np.ndarray) -> float:
    x, y, w, h = face[:4]
    H, W = frame.shape[:2]
    x1, y1 = int(max(0, x)), int(max(0, y))
    x2, y2 = int(min(W, x + w)), int(min(H, y + h))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return 0.0
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (112, 112))

    sharp = min(1.0, cv2.Laplacian(gray, cv2.CV_64F).var() / 250.0)
    size = min(1.0, min(w, h) / 180.0)
    bright = 1.0 - min(1.0, abs(float(gray.mean()) - 130.0) / 130.0)

    re, le, nose = face[4:6], face[6:8], face[8:10]
    eye_dist = max(1.0, float(np.linalg.norm(le - re)))
    yaw = abs(float(nose[0] - (re[0] + le[0]) / 2)) / eye_dist        # 0 = looking straight
    tilt = abs(float(le[1] - re[1])) / eye_dist
    frontal = max(0.0, 1.0 - 2.5 * yaw) * max(0.0, 1.0 - tilt)

    return float(face[14]) * (0.3 + 0.7 * size) * np.sqrt(sharp) * frontal * (0.5 + 0.5 * bright)


def aligned_photo(frame: np.ndarray, face: np.ndarray, size: int = PHOTO_SIZE) -> np.ndarray:
    """Rotate around the face so the eyes are horizontal, then take a square crop with margin."""
    x, y, w, h = face[:4]
    re, le = face[4:6], face[6:8]
    angle = float(np.degrees(np.arctan2(le[1] - re[1], le[0] - re[0])))
    cx, cy = float(x + w / 2), float(y + h / 2)
    side = 1.7 * max(w, h)
    M = cv2.getRotationMatrix2D((cx, cy), angle, size / side)
    M[0, 2] += size / 2 - cx
    M[1, 2] += size / 2 - cy
    return cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


class PhotoKeeper:
    def __init__(self, faces_dir: Path):
        self.dir = faces_dir
        self.dir.mkdir(exist_ok=True)
        self.meta_path = self.dir / "quality.json"
        try:
            self.quality = {int(k): v for k, v in json.loads(self.meta_path.read_text()).items()}
        except (OSError, ValueError):
            self.quality = {}
        self._lock = threading.Lock()

    def consider(self, pid: int, frame: np.ndarray, face: np.ndarray) -> bool:
        """Called on every good recognition; saves the photo if it beats the stored one."""
        q = face_quality(frame, face)
        path = self.dir / f"{pid}.jpg"
        with self._lock:
            old = self.quality.get(pid, 0.0) if path.exists() else 0.0
            if q <= 0.05 or q < old * IMPROVE_BY:
                return False
            tmp = self.dir / f".{pid}.tmp.jpg"
            cv2.imwrite(str(tmp), aligned_photo(frame, face), [cv2.IMWRITE_JPEG_QUALITY, 92])
            tmp.replace(path)                      # atomic: readers never see a half file
            self.quality[pid] = q
            self.meta_path.write_text(json.dumps(self.quality))
        log.info(f"Better photo saved for #{pid} (quality {old:.2f} -> {q:.2f})")
        return True
