"""The full app with a smooth, detailed screen.

Three threads:
  source   -> reads the webcam / video as fast as it delivers (~30 fps)
  pipeline -> YOLO + tracking + face & object recognition + events
  UI (main)-> draws the NEWEST frame with the latest AI results, smoothed

    python -m target_tracker                      # webcam
    python -m target_tracker --source demo.mp4    # video file
    uvicorn target_tracker.dashboard:app          # web dashboard (second terminal)

Keys:  q = quit   c = clear target   n = name target   t = trails   f = face boxes
       z = draw a zone (click corners, z / Enter = finish)   x = delete all zones
Mouse: left click on a person or object = lock as target
"""
import argparse
import logging

import cv2

from . import __version__, setup_logging
from .camera import CameraStream
from .config import load_config
from .face_photos import PhotoKeeper
from .hud import HUD
from .paths import FACES_DIR, OBJECTS_DIR, migrate_legacy_layout
from .pipeline import Pipeline
from .tracking import pick_device
from .zones import ZoneEditor, load_zones, save_zones

log = logging.getLogger("target_tracker")
WINDOW = "Target Tracker"


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="target-tracker", description="Real-time detect, track and recognize.")
    p.add_argument("--config", help="YAML settings file (default: configs/config.yaml)")
    p.add_argument("--source", help="camera index or video file / URL")
    p.add_argument("--loop", action="store_true", default=None, help="repeat a video file")
    p.add_argument("--model", help="YOLO weights, e.g. yolov8s.pt")
    p.add_argument("--conf", type=float)
    p.add_argument("--people-only", action="store_true", default=None, help="track only people")
    p.add_argument("--no-sound", dest="sound", action="store_false", default=None)
    p.add_argument("--log-level", help="DEBUG, INFO, WARNING")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    cfg = load_config(a.config, source=a.source, loop=a.loop, model=a.model, conf=a.conf,
                      people_only=a.people_only, sound=a.sound, log_level=a.log_level)
    setup_logging(cfg.log_level)
    migrate_legacy_layout()

    from ultralytics import YOLO  # heavy import: only when the app really starts

    cam = CameraStream(cfg.source, mirror=cfg.mirror, loop=cfg.loop)
    device = pick_device()
    model = YOLO(cfg.model)
    zones = load_zones(cfg.zones)
    classes = [i for i, n in model.names.items() if n == "person"] if cfg.people_only else None
    pipe = Pipeline(cam, model, device, cfg.tracker, cfg.conf, cfg.db, zones,
                    on_face=PhotoKeeper(FACES_DIR).consider, sound=cfg.sound,
                    objects_dir=OBJECTS_DIR, classes=classes)
    pipe.start()
    log.info("Target Tracker %s | device %s | %d zones", __version__, device, len(zones))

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

    try:
        while True:
            if pipe.error:
                log.error("AI thread stopped: %s", pipe.error)
                break
            if cam.ended:
                log.info("Video finished.")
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
                        save_zones(cfg.zones, zones)
                        log.info("%s saved", zone.name)
            elif key == ord("x"):
                zones.clear()
                save_zones(cfg.zones, zones)
                log.info("All zones deleted")
            elif key == ord("n"):
                ident = pipe.snapshot.target_ident
                if ident is None:
                    log.warning("Lock a recognized person or object first (click on it), then press n.")
                else:
                    name = input(f"Name for {pipe.snapshot.target_label} (video pauses while typing): ").strip()
                    if name:
                        pipe.rename(ident, name)
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
