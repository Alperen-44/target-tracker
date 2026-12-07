"""Step 4 (learning example): detect -> track -> recognize faces with a persistent database.

Keys:  q = quit   c = clear target   t = trails   f = face boxes   n = name the locked target
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere
from collections import defaultdict, deque

import cv2
from ultralytics import YOLO

from target_tracker.face_db import FaceDB
from target_tracker.face_engine import FaceEngine
from target_tracker.face_identity import ENROLL_AFTER, IdentityManager
from target_tracker.paths import CONFIG_DIR, DB_PATH, migrate_legacy_layout
from target_tracker.tracking import TRAIL_LEN, StableIDMapper, TargetLock, color_for_id, pick_device
from target_tracker.utils import FPSCounter, draw_label, open_camera

WINDOW = "Step 4 - Recognition"


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect + track + recognize with a face database")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--tracker", default=str(CONFIG_DIR / "tracker.yaml"))
    parser.add_argument("--db", default=str(DB_PATH))
    args = parser.parse_args()
    migrate_legacy_layout()

    model = YOLO(args.model)
    device = pick_device()
    print(f"Using device: {device}")
    person_cls = [i for i, n in model.names.items() if n == "person"]

    db = FaceDB(args.db)
    print(f"Face database: {args.db} ({len(db.names)} known persons)")
    ids = IdentityManager(db, FaceEngine())

    cap = open_camera(args.camera)
    fps = FPSCounter()
    mapper, lock = StableIDMapper(), TargetLock()
    lock_person: int | None = None
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    show_trails, show_faces = True, True
    frame_idx = 0

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, lock.on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame_idx += 1

        result = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf,
                             classes=person_cls, device=device, verbose=False)[0]
        raw_boxes, raw_labels = {}, {}
        if result.boxes.id is not None:
            for box, tid in zip(result.boxes.xyxy, result.boxes.id):
                raw_boxes[int(tid)] = tuple(map(int, box))
                raw_labels[int(tid)] = "person"
        boxes, _, _ = mapper.update(raw_boxes, raw_labels)

        faces = ids.update(frame, frame_idx, boxes)

        # --- target lock follows the PERSON, not just the track ---
        lock.resolve_click(boxes)
        if lock.target_id is not None and ids.person_of(lock.target_id) is not None:
            lock_person = ids.person_of(lock.target_id)
        if lock_person is not None and lock.target_id not in boxes:
            for tid in boxes:
                if ids.person_of(tid) == lock_person:
                    print(f"Target {db.label(lock_person)} found again (track T{tid})")
                    lock.target_id, lock.lost_frames = tid, 0
                    break
        status = lock.update(boxes)

        # --- drawing ---
        for tid, (x1, y1, x2, y2) in boxes.items():
            trails[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))
            pid = ids.person_of(tid)
            is_target = tid == lock.target_id
            color = (0, 0, 255) if is_target else (color_for_id(pid) if pid else (180, 180, 180))
            thick = 4 if is_target else 2

            if show_trails and len(trails[tid]) > 1:
                pts = list(trails[tid])
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], color, max(1, thick * i // len(pts)))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            if pid:
                tag = f"{db.label(pid)}  [T{tid}]"
            else:
                tag = f"T{tid} unknown ({ids.progress(tid)}/{ENROLL_AFTER})"
            draw_label(frame, ("TARGET " if is_target else "") + tag, (x1, max(y1, 20)), color=color)
            if is_target:
                cv2.drawMarker(frame, ((x1 + x2) // 2, (y1 + y2) // 2), (0, 0, 255),
                               cv2.MARKER_CROSS, 24, 2)

        if show_faces:
            for f in faces:
                fx, fy, fw, fh = map(int, f[:4])
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 255, 255), 1)

        for tid in list(trails):
            if tid not in boxes:
                del trails[tid]

        draw_label(frame, f"FPS: {fps.update():.1f} | people: {len(boxes)} | known in DB: {len(db.names)}",
                   (10, 30), color=(255, 255, 0))
        if status:
            who = f" = {db.label(lock_person)}" if lock_person else ""
            draw_label(frame, status + who, (10, 60),
                       color=(0, 255, 0) if "TRACKING" in status else (0, 0, 255))
        else:
            draw_label(frame, "Click on a person to lock target", (10, 60), color=(200, 200, 200))

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            lock.clear()
            lock_person = None
        elif key == ord("t"):
            show_trails = not show_trails
        elif key == ord("f"):
            show_faces = not show_faces
        elif key == ord("n"):
            if lock_person is None:
                print("Lock a recognized person first (click on them), then press n.")
            else:
                name = input(f"Name for {db.label(lock_person)} (video pauses while typing): ").strip()
                if name:
                    db.rename(lock_person, name)
                    print(f"Saved: {db.label(lock_person)}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
