"""Shared helpers: camera opening and FPS measurement."""
import platform
import time

import cv2


def open_camera(index: int = 0, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """Open the webcam. On Windows, DirectShow opens much faster than the default backend."""
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise RuntimeError(
            f"Camera {index} could not be opened. "
            "Try another index (--camera 1) or close apps that use the camera."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


class FPSCounter:
    """Smoothed FPS (exponential moving average) so the number doesn't jump around."""

    def __init__(self, smoothing: float = 0.9):
        self.smoothing = smoothing
        self.fps = 0.0
        self._last = time.perf_counter()

    def update(self) -> float:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        if dt > 0:
            current = 1.0 / dt
            self.fps = current if self.fps == 0 else self.smoothing * self.fps + (1 - self.smoothing) * current
        return self.fps


def draw_label(frame, text: str, org: tuple[int, int], color=(0, 255, 0)) -> None:
    """Text with a dark background so it stays readable on any image."""
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    (w, h), base = cv2.getTextSize(text, font, scale, thick)
    x, y = org
    cv2.rectangle(frame, (x, y - h - base - 4), (x + w + 6, y + 2), (0, 0, 0), -1)
    cv2.putText(frame, text, (x + 3, y - base), font, scale, color, thick, cv2.LINE_AA)
