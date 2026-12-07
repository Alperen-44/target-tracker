"""Threaded webcam reader: always holds the NEWEST frame, so nothing waits on the camera."""
import threading
import time

import cv2

from utils import FPSCounter, open_camera


class CameraStream:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, mirror: bool = True):
        self.cap = open_camera(index, width, height)
        self.mirror = mirror
        self.frame = None
        self.frame_id = 0
        self.fps = FPSCounter()
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self.frame = frame
                self.frame_id += 1
            self.fps.update()

    def read(self):
        """(frame_id, frame). Frames are never modified in place, so no copy is needed."""
        with self._lock:
            return self.frame_id, self.frame

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()
