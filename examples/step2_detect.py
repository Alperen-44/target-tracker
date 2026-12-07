"""Step 2: detect people (or other objects) in every frame with YOLO.

The model file (yolov8n.pt, ~6 MB) is downloaded automatically on first run.
Keys:  q = quit
"""
import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from target_tracker.utils import FPSCounter, draw_label, open_camera


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO detection on webcam")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="yolov8n.pt", help="n = fastest; s/m = more accurate, slower")
    parser.add_argument("--conf", type=float, default=0.5, help="minimum confidence (0-1)")
    parser.add_argument("--classes", default="person",
                        help="comma-separated class names to keep, or 'all' (e.g. person,cell phone)")
    args = parser.parse_args()

    model = YOLO(args.model)
    names = model.names  # {0: 'person', 1: 'bicycle', ...}

    class_ids = None
    if args.classes != "all":
        wanted = {c.strip() for c in args.classes.split(",")}
        class_ids = [i for i, n in names.items() if n in wanted]
        unknown = wanted - {names[i] for i in class_ids}
        if unknown:
            raise SystemExit(f"Unknown class(es): {unknown}. Available: {sorted(names.values())}")

    cap = open_camera(args.camera)
    fps = FPSCounter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        result = model(frame, conf=args.conf, classes=class_ids, verbose=False)[0]

        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = f"{names[int(box.cls)]} {float(box.conf):.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            draw_label(frame, label, (x1, max(y1, 20)))

        draw_label(frame, f"FPS: {fps.update():.1f}  |  objects: {len(result.boxes)}", (10, 30),
                   color=(255, 255, 0))
        cv2.imshow("Step 2 - Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
