"""Step 3: multi-object tracking with persistent IDs (ByteTrack) + target lock.

Every detected object gets an ID that stays the same across frames.
Click on an object to lock it as THE target; the system follows it,
shows its trail, and reports when it is lost / reacquired.

Keys:  q = quit   c = clear target lock   t = toggle trails   r = show raw tracker IDs
Mouse: left click on a box = lock that object as target
"""
import argparse
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

from utils import FPSCounter, draw_label, open_camera

WINDOW = "Step 3 - Tracking"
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
                    print(f"ID switch hidden: tracker ID {rid} -> stable ID {sid}")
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
            print(f"Target locked: ID {self.target_id}")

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
            print(f"ID switch: target ID {self.target_id} -> {best} (lock handed over)")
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
                print(f"Target ID {self.target_id} reacquired after {self.lost_frames} frames")
            self.lost_frames = 0
            self.last_box = boxes[self.target_id]
            return f"TARGET ID {self.target_id}: TRACKING"
        self.lost_frames += 1
        return f"TARGET ID {self.target_id}: LOST ({self.lost_frames} frames)"

    def clear(self):
        self.target_id = None
        self.lost_frames = 0
        self.last_box = None


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO + ByteTrack tracking on webcam")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.1,
                        help="keep LOW: ByteTrack needs weak detections to keep IDs alive")
    parser.add_argument("--classes", default="person", help="comma-separated names or 'all'")
    parser.add_argument("--tracker", default="tracker.yaml", help="tracker.yaml (tuned), bytetrack.yaml or botsort.yaml")
    args = parser.parse_args()

    model = YOLO(args.model)
    device = pick_device()
    print(f"Using device: {device}")
    names = model.names
    class_ids = None
    if args.classes != "all":
        wanted = {c.strip() for c in args.classes.split(",")}
        class_ids = [i for i, n in names.items() if n in wanted]
        if not class_ids:
            raise SystemExit(f"No valid classes. Available: {sorted(names.values())}")

    cap = open_camera(args.camera)
    fps = FPSCounter()
    lock = TargetLock()
    mapper = StableIDMapper()
    show_raw = False
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    show_trails = True

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, lock.on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        # persist=True keeps tracker state between calls -> IDs survive across frames
        result = model.track(
            frame, persist=True, tracker=args.tracker,
            conf=args.conf, classes=class_ids, device=device, verbose=False,
        )[0]

        raw_boxes: dict[int, tuple[int, int, int, int]] = {}
        raw_labels: dict[int, str] = {}
        if result.boxes.id is not None:
            for box, tid, cls in zip(result.boxes.xyxy, result.boxes.id, result.boxes.cls):
                raw_boxes[int(tid)] = tuple(map(int, box))
                raw_labels[int(tid)] = names[int(cls)]

        boxes, labels, raw_ids = mapper.update(raw_boxes, raw_labels)
        for tid, (x1, y1, x2, y2) in boxes.items():
            trails[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))

        lock.resolve_click(boxes)
        status = lock.update(boxes)

        for tid, (x1, y1, x2, y2) in boxes.items():
            is_target = tid == lock.target_id
            color = (0, 0, 255) if is_target else color_for_id(tid)
            thickness = 4 if is_target else 2

            if show_trails and len(trails[tid]) > 1:
                pts = list(trails[tid])
                for i in range(1, len(pts)):
                    w = max(1, int(thickness * i / len(pts)))
                    cv2.line(frame, pts[i - 1], pts[i], color, w)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            tag = f"{'TARGET ' if is_target else ''}ID {tid} {labels[tid]}"
            if show_raw:
                tag += f" (raw {raw_ids[tid]})"
            draw_label(frame, tag, (x1, max(y1, 20)), color=color)

            if is_target:  # crosshair on target center
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.drawMarker(frame, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)

        # Drop trails of IDs that are gone, so memory doesn't grow forever
        for tid in list(trails):
            if tid not in boxes and tid != lock.target_id:
                del trails[tid]

        draw_label(frame, f"FPS: {fps.update():.1f} | tracked: {len(boxes)}", (10, 30),
                   color=(255, 255, 0))
        if status:
            draw_label(frame, status, (10, 60),
                       color=(0, 255, 0) if "TRACKING" in status else (0, 0, 255))
        else:
            draw_label(frame, "Click on an object to lock target", (10, 60), color=(200, 200, 200))

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            lock.clear()
            print("Target lock cleared")
        if key == ord("t"):
            show_trails = not show_trails
        if key == ord("r"):
            show_raw = not show_raw

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
