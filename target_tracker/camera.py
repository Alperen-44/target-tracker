"""Threaded frame source: a webcam or a video file.

Always holds the NEWEST frame, so the UI and the AI never wait on I/O.
Video files are played at their own frame rate (not as fast as possible), so
results are comparable with a live camera; set loop=True to repeat them.
"""
import logging
import threading
import time

import cv2

from .utils import FPSCounter, open_camera

log = logging.getLogger(__name__)


def is_camera(source) -> bool:
    return isinstance(source, int) or (isinstance(source, str) and source.isdigit())


class CameraStream:
    def __init__(self, source="0", width: int = 1280, height: int = 720, mirror: bool = True,
                 loop: bool = False):
        self.live = is_camera(source)
        if self.live:
            self.cap = open_camera(int(source), width, height)
        else:
            self.cap = cv2.VideoCapture(str(source))
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open video source: {source}")
        self.mirror = mirror and self.live
        self.loop = loop
        src_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.period = 1.0 / src_fps if (not self.live and src_fps and src_fps < 240) else 0.0
        self.frame = None
        self.frame_id = 0
        self.ended = False
        self.fps = FPSCounter()
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        log.info("Source: %s (%s)", source, "camera" if self.live else f"video, {src_fps:.0f} fps")

    def _loop(self) -> None:
        next_t = time.perf_counter()
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                if self.live:
                    time.sleep(0.01)
                    continue
                if self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.ended = True
                break
            if self.mirror:
                frame = cv2.flip(frame, 1)
            if self.period:                      # pace video files to real time
                next_t += self.period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()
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
