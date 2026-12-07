"""Step 5: full app with a smooth, detailed screen.

Three threads:
  camera   -> reads the webcam as fast as it delivers (~30 fps)
  pipeline -> YOLO + tracking + face recognition + events (as fast as the AI can)
  UI (main)-> draws the NEWEST camera frame with the latest AI results, smoothed

Run the dashboard in a second terminal:  uvicorn dashboard:app --port 8000

Keys:  q = quit   c = clear target   n = name target   t = trails   f = face boxes
       z = draw a zone (click corners, z / Enter = finish)   x = delete all zones
Mouse: left click on a person or object = lock as target
Use --people-only to track only people.
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from camera import CameraStream
from face_photos import PhotoKeeper
from hud import HUD
from pipeline import Pipeline
from step3_track import pick_device
from zones import ZoneEditor, load_zones, save_zones

WINDOW = "Target Tracker"
FACES_DIR = Path(__file__).parent / "faces"
OBJECTS_DIR = Path(__file__).parent / "objects"


def main() -> None:
    parser = argparse.ArgumentParser(description="Target Tracker - full app")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--tracker", default="tracker.yaml")
    parser.add_argument("--db", default="faces.db")
    parser.add_argument("--zones", default="zones.json")
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--people-only", action="store_true", help="track only people (like before)")
    args = parser.parse_args()

    cam = CameraStream(args.camera)
    device = pick_device()
    model = YOLO(args.model)
    zones = load_zones(args.zones)
    classes = [i for i, n in model.names.items() if n == "person"] if args.people_only else None
    pipe = Pipeline(cam, model, device, args.tracker, args.conf, args.db, zones,
                    on_face=PhotoKeeper(FACES_DIR).consider, sound=not args.no_sound,
                    objects_dir=OBJECTS_DIR, classes=classes)
    pipe.start()

    hud = HUD(FACES_DIR, OBJECTS_DIR)
    editor = ZoneEditor()
    show_trails, show_faces = True, True

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        pt = hud.to_frame(x, y)
        if pt is None:
            return
        if editor.active:
            editor.add(*pt)
        else:
            pipe.click(*pt)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    last_fid = -1

    while True:
        if pipe.error:
            print(f"AI thread stopped: {pipe.error}")
            break
        fid, frame = cam.read()
        if frame is not None and fid != last_fid:
            last_fid = fid
            snap = pipe.snapshot
            canvas = hud.render(frame, snap, zones, editor, cam.fps.fps, show_trails, show_faces,
                                ready=pipe.ready.is_set() and snap.frame_id > 0)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
        else:
            key = cv2.waitKey(4) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("c"):
            pipe.clear_target()
        elif key == ord("t"):
            show_trails = not show_trails
        elif key == ord("f"):
            show_faces = not show_faces
        elif key == ord("z") or (key == 13 and editor.active):
            if not editor.active:
                editor.start()
            else:
                zone = editor.finish(zones)
                if zone:
                    zones.append(zone)
                    save_zones(args.zones, zones)
                    print(f"{zone.name} saved to {args.zones}")
        elif key == ord("x"):
            zones.clear()
            save_zones(args.zones, zones)
            print("All zones deleted.")
        elif key == ord("n"):
            ident = pipe.snapshot.target_ident
            if ident is None:
                print("Lock a recognized person or object first (click on it), then press n.")
            else:
                name = input(f"Name for {pipe.snapshot.target_label} (video pauses while typing): ").strip()
                if name:
                    pipe.rename(ident, name)

    pipe.stop()
    cam.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
