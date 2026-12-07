"""Tracking helpers: stable IDs on top of ByteTrack, click-to-lock target, device choice."""
import logging
from collections import deque  # noqa: F401  (re-exported for examples)

import cv2
import numpy as np

log = logging.getLogger(__name__)

TRAIL_LEN = 40


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Stable, distinct color per ID (BGR)."""
    hue = (track_id * 37) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def pick_device() -> str:
    """Use Apple Silicon GPU (MPS) or CUDA if available, otherwise CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class StableIDMapper:
    """Second layer on top of the tracker that hides ID switches.

    The tracker (ByteTrack) only matches boxes by position/overlap, so after a brief
    dropout it sometimes opens a NEW raw ID for the same object. When a new raw ID
    appears, we look for a stable ID of the same class that disappeared recently
    near the same spot and reuse it. Otherwise a fresh stable ID is created.
    """

    def __init__(self, max_gap: int = 60, max_dist: float = 1.0):
        self.max_gap = max_gap      # frames a lost stable ID can still be reclaimed
        self.max_dist = max_dist    # max center distance, in units of last box diagonal
        self.raw_to_stable: dict[int, int] = {}
        self.last_seen: dict[int, tuple[int, tuple[int, int, int, int], str]] = {}
        self.next_id = 1
        self.frame = 0

    def _match_lost(self, box, label, active: set[int]) -> int | None:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        best, best_d = None, float("inf")
        for sid, (f, (x1, y1, x2, y2), lbl) in self.last_seen.items():
            if sid in active or lbl != label or self.frame - f > self.max_gap:
                continue
            diag = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
            d = (((x1 + x2) / 2 - cx) ** 2 + ((y1 + y2) / 2 - cy) ** 2) ** 0.5 / diag
            if d < best_d:
                best, best_d = sid, d
        return best if best_d <= self.max_dist else None

    def update(self, raw_boxes: dict, raw_labels: dict) -> tuple[dict, dict, dict]:
        """Return (boxes, labels, raw_ids) keyed by stable ID."""
        self.frame += 1
        active = {self.raw_to_stable[r] for r in raw_boxes if r in self.raw_to_stable}
        boxes, labels, raw_ids = {}, {}, {}
        for rid, box in raw_boxes.items():
            if rid not in self.raw_to_stable:
                sid = self._match_lost(box, raw_labels[rid], active)
                if sid is None:
                    sid, self.next_id = self.next_id, self.next_id + 1
                else:
                    log.info(f"ID switch hidden: tracker ID {rid} -> stable ID {sid}")
                self.raw_to_stable[rid] = sid
                active.add(sid)
            sid = self.raw_to_stable[rid]
            boxes[sid], labels[sid], raw_ids[sid] = box, raw_labels[rid], rid
            self.last_seen[sid] = (self.frame, box, raw_labels[rid])
        # forget very old entries so memory stays bounded
        for sid, (f, _, _) in list(self.last_seen.items()):
            if self.frame - f > self.max_gap * 4:
                del self.last_seen[sid]
        return boxes, labels, raw_ids


class TargetLock:
    """Remembers which ID the user selected and how long it has been missing.

    If the tracker gives the target a NEW ID (ID switch), the lock is handed over
    to a newly appeared box that is close to where the target was last seen.
    """

    MAX_LOST_FRAMES = 150      # give up re-acquiring after this many frames
    HANDOFF_DIST = 1.0         # max center distance, in units of last box diagonal

    def __init__(self):
        self.target_id: int | None = None
        self.lost_frames = 0
        self.pending_click: tuple[int, int] | None = None
        self.last_box: tuple[int, int, int, int] | None = None
        self.seen_ids: set[int] = set()

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pending_click = (x, y)

    def resolve_click(self, boxes: dict[int, tuple[int, int, int, int]]) -> None:
        """If the user clicked, pick the smallest box containing the click point."""
        if self.pending_click is None:
            return
        x, y = self.pending_click
        self.pending_click = None
        hits = [
            (tid, (x2 - x1) * (y2 - y1))
            for tid, (x1, y1, x2, y2) in boxes.items()
            if x1 <= x <= x2 and y1 <= y <= y2
        ]
        if hits:
            self.target_id = min(hits, key=lambda h: h[1])[0]
            self.lost_frames = 0
            self.last_box = boxes[self.target_id]
            log.info(f"Target locked: ID {self.target_id}")
    def _try_handoff(self, boxes: dict[int, tuple[int, int, int, int]], new_ids: set[int]) -> bool:
        """Transfer the lock to the closest newly-created ID near the last known position."""
        if self.last_box is None or not new_ids:
            return False
        x1, y1, x2, y2 = self.last_box
        lcx, lcy = (x1 + x2) / 2, (y1 + y2) / 2
        diag = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
        best, best_d = None, float("inf")
        for tid in new_ids:
            bx1, by1, bx2, by2 = boxes[tid]
            d = (((bx1 + bx2) / 2 - lcx) ** 2 + ((by1 + by2) / 2 - lcy) ** 2) ** 0.5 / diag
            if d < best_d:
                best, best_d = tid, d
        if best is not None and best_d <= self.HANDOFF_DIST:
            log.info(f"ID switch: target ID {self.target_id} -> {best} (lock handed over)")
            self.target_id = best
            return True
        return False

    def update(self, boxes: dict[int, tuple[int, int, int, int]]) -> str | None:
        """Update lock state with this frame's boxes; return a status string for the HUD."""
        visible = set(boxes)
        new_ids = visible - self.seen_ids
        self.seen_ids |= visible

        if self.target_id is None:
            return None
        if self.target_id not in visible and self.lost_frames < self.MAX_LOST_FRAMES:
            self._try_handoff(boxes, new_ids)
        if self.target_id in visible:
            if self.lost_frames > 0:
                log.info(f"Target ID {self.target_id} reacquired after {self.lost_frames} frames")
            self.lost_frames = 0
            self.last_box = boxes[self.target_id]
            return f"TARGET ID {self.target_id}: TRACKING"
        self.lost_frames += 1
        return f"TARGET ID {self.target_id}: LOST ({self.lost_frames} frames)"

    def clear(self):
        self.target_id = None
        self.lost_frames = 0
        self.last_box = None
