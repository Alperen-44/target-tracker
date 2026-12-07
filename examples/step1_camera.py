"""Step 1: read frames from the webcam and show FPS.

Keys:  q = quit   s = save screenshot   m = toggle mirror
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from target_tracker.utils import FPSCounter, draw_label, open_camera


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam + FPS test")
    parser.add_argument("--camera", type=int, default=0, help="camera index (0 = built-in)")
    args = parser.parse_args()

    cap = open_camera(args.camera)
    fps = FPSCounter()
    mirror = True
    Path("screenshots").mkdir(exist_ok=True)

    print("Running. q: quit | s: screenshot | m: mirror")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame could not be read, stopping.")
            break

        if mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        draw_label(frame, f"FPS: {fps.update():.1f}", (10, 30))
        draw_label(frame, f"{w}x{h}", (10, 60), color=(255, 255, 0))

        cv2.imshow("Step 1 - Camera", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            path = f"screenshots/shot_{int(time.time())}.jpg"
            cv2.imwrite(path, frame)
            print(f"Saved: {path}")
        if key == ord("m"):
            mirror = not mirror

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
