"""Step 3 (learning example): multi-object tracking with persistent IDs + click-to-lock target.

Keys:  q = quit   c = clear target lock   t = toggle trails   r = show raw tracker IDs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere
from collections import defaultdict, deque

import cv2
from ultralytics import YOLO

from target_tracker.paths import ROOT
from target_tracker.tracking import TRAIL_LEN, StableIDMapper, TargetLock, color_for_id, pick_device
from target_tracker.utils import FPSCounter, draw_label, open_camera

WINDOW = "Step 3 - Tracking"


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO + ByteTrack tracking on webcam")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.1,
                        help="keep LOW: ByteTrack needs weak detections to keep IDs alive")
    parser.add_argument("--classes", default="person", help="comma-separated names or 'all'")
    parser.add_argument("--tracker", default=str(ROOT / "configs" / "tracker.yaml"),
                        help="tuned config, or bytetrack.yaml / botsort.yaml")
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
