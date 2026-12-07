"""AI pipeline running in its own thread: detect -> track -> identify -> events.

Everything YOLO knows (80 classes) is tracked. People are identified by FACE,
everything else by APPEARANCE (shape + colors). Both are remembered in faces.db.

The UI never waits for this thread: it reads the latest Snapshot. Commands from the
UI (click, clear, rename) go through a queue so all database/tracker state is
touched by this thread only.
"""
import logging
import platform
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .camera import CameraStream
from .events import EventTracker
from .face_db import FaceDB
from .face_engine import FaceEngine
from .face_identity import ENROLL_AFTER, IdentityManager
from .object_db import ObjectDB
from .object_engine import ObjectEngine
from .object_identity import ENROLL_AFTER as OBJ_ENROLL_AFTER
from .object_identity import ObjectIdentityManager
from .paths import OBJECTS_DIR
from .tracking import StableIDMapper, TargetLock
from .utils import FPSCounter

log = logging.getLogger(__name__)

DB_POLL_SECONDS = 1.0


@dataclass
class Person:   # any tracked thing (kept the name for compatibility)
    tid: int
    box: tuple[int, int, int, int]
    pid: int | None            # person id (people) - None for objects
    label: str
    progress: int              # samples collected while unknown
    since: float               # when this track appeared
    zones: list[str]
    similarity: float = 0.0    # match score, 0 if unknown
    kind: str = "person"       # person | object
    cls: str = "person"        # YOLO class name
    oid: int | None = None     # object id (objects)
    hint: str | None = None    # e.g. "come closer", "verifying identity..."
    enroll_max: int = ENROLL_AFTER

    @property
    def ident(self):
        if self.pid is not None:
            return ("P", self.pid)
        if self.oid is not None:
            return ("O", self.oid)
        return None


@dataclass
class Snapshot:
    frame_id: int = 0
    ts: float = 0.0                    # when the analysed frame was taken
    frame_shape: tuple = (720, 1280)
    people: list[Person] = field(default_factory=list)
    faces: np.ndarray = field(default_factory=lambda: np.empty((0, 15)))
    target_tid: int | None = None
    target_pid: int | None = None      # kept for compatibility (person targets)
    target_ident: tuple | None = None  # ("P", id) or ("O", id)
    target_label: str | None = None
    target_status: str | None = None   # TRACKING / LOST
    target_lost_frames: int = 0
    target_since: float = 0.0
    occupied_zones: set = field(default_factory=set)
    events: list = field(default_factory=list)   # (time, kind, text)
    alert: tuple[str, float] | None = None       # (message, time)
    ai_fps: float = 0.0
    latency_ms: float = 0.0
    known: int = 0
    known_objects: int = 0
    device: str = "cpu"


class Pipeline(threading.Thread):
    def __init__(self, cam: CameraStream, model, device: str, tracker_cfg: str, conf: float,
                 db_path: str, zones: list, on_face=None, sound: bool = True,
                 objects_dir: Path | None = None, classes: list[int] | None = None,
                 face_engine=None, object_engine=None, on_snapshot=None):
        super().__init__(daemon=True)
        self.cam, self.model, self.device = cam, model, device
        self.tracker_cfg, self.conf = tracker_cfg, conf
        self.classes = classes            # None = everything YOLO knows
        self.face_engine, self.object_engine = face_engine, object_engine   # injectable for tests
        self.on_snapshot = on_snapshot    # optional callback(Snapshot) after every frame (benchmarks)
        self.frames_done = 0
        self.db_path, self.on_face, self.sound = db_path, on_face, sound
        self.objects_dir = objects_dir or OBJECTS_DIR
        self.zones = zones                # shared list, edited by the UI thread
        self.commands: queue.Queue = queue.Queue()
        self.snapshot = Snapshot(device=device)
        self.ready = threading.Event()
        self.error: str | None = None
        self._running = True

    # ---------- UI -> pipeline ----------
    def click(self, x: int, y: int):  self.commands.put(("click", x, y))
    def clear_target(self):           self.commands.put(("clear",))
    def rename(self, ident, name):    self.commands.put(("rename", ident, name))
    def stop(self):                   self._running = False

    def _beep(self):
        if not self.sound:
            return
        if platform.system() == "Darwin":
            subprocess.Popen(["afplay", "/System/Library/Sounds/Glass.aiff"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            print("\a", end="", flush=True)  # terminal bell

    def run(self) -> None:
        try:
            self._run()
        except Exception as e:   # surface the error instead of silently freezing the UI
            log.exception("AI pipeline crashed")
            self.error = f"{type(e).__name__}: {e}"

    def _run(self) -> None:
        # SQLite connections must be created in the thread that uses them
        db = FaceDB(self.db_path)
        odb = ObjectDB(self.db_path)
        ids = IdentityManager(db, self.face_engine or FaceEngine(), on_face=self.on_face)
        oids = ObjectIdentityManager(odb, self.object_engine or ObjectEngine(), self.objects_dir)
        events = EventTracker(db)
        mapper, lock = StableIDMapper(), TargetLock()
        lock_ident, lock_since = None, 0.0
        first_seen: dict[int, float] = {}
        fps = FPSCounter()
        last_id, n, last_poll, last_beep = -1, 0, 0.0, 0.0
        alert = None
        names = self.model.names
        self.ready.set()

        while self._running:
            fid, frame = self.cam.read()
            if frame is None or fid == last_id:
                time.sleep(0.003)
                continue
            last_id, n = fid, n + 1
            t0, frame_ts = time.perf_counter(), time.time()

            while not self.commands.empty():
                cmd = self.commands.get()
                if cmd[0] == "click":
                    lock.pending_click = (cmd[1], cmd[2])
                elif cmd[0] == "clear":
                    lock.clear()
                    lock_ident = None
                elif cmd[0] == "rename":
                    kind, i = cmd[1]
                    (db.rename if kind == "P" else odb.rename)(i, cmd[2])

            now = time.time()
            if now - last_poll > DB_POLL_SECONDS:
                last_poll = now
                changed = db.refresh_if_changed()
                changed = odb.refresh_if_changed() or changed
                if changed:
                    ids.forget_missing_persons()
                    oids.forget_missing()
                    if lock_ident and lock_ident[1] not in (db.names if lock_ident[0] == "P" else odb.info):
                        lock_ident = None

            result = self.model.track(frame, persist=True, tracker=self.tracker_cfg, conf=self.conf,
                                      classes=self.classes, device=self.device, verbose=False)[0]
            raw_boxes, raw_labels = {}, {}
            if result.boxes.id is not None:
                for box, tid, cls in zip(result.boxes.xyxy, result.boxes.id, result.boxes.cls):
                    raw_boxes[int(tid)] = tuple(map(int, box))
                    raw_labels[int(tid)] = names[int(cls)]
            boxes, labels, _ = mapper.update(raw_boxes, raw_labels)

            person_boxes = {t: b for t, b in boxes.items() if labels[t] == "person"}
            object_boxes = {t: b for t, b in boxes.items() if labels[t] != "person"}
            faces = ids.update(frame, n, person_boxes)
            oids.update(frame, n, object_boxes, labels)

            def ident_of(tid, labels=labels):
                if labels.get(tid) == "person":
                    pid = ids.person_of(tid)
                    return ("P", pid) if pid is not None else None
                oid = oids.object_of(tid)
                return ("O", oid) if oid is not None else None

            def label_of(tid, labels=labels):
                ident = ident_of(tid)
                if ident is None:
                    return f"Unknown {labels[tid]} T{tid}" if labels[tid] != "person" else f"Unknown T{tid}"
                return db.label(ident[1]) if ident[0] == "P" else odb.label(ident[1])

            # target lock follows the identity (person or object)
            prev_target = lock.target_id
            lock.resolve_click(boxes)
            if lock.target_id != prev_target and lock.target_id is not None:
                lock_since = now
                lock_ident = ident_of(lock.target_id)
            if lock.target_id in boxes and ident_of(lock.target_id) is not None:
                lock_ident = ident_of(lock.target_id)
            if lock_ident is not None and lock.target_id not in boxes:
                for tid in boxes:
                    if ident_of(tid) == lock_ident:
                        lock.target_id, lock.lost_frames = tid, 0
                        break
            status = lock.update(boxes)

            alerts = events.update(n, boxes, ident_of, label_of, list(self.zones))
            if alerts:
                alert = (alerts[-1], now)
                if now - last_beep > 1.0:
                    self._beep()
                    last_beep = now

            for tid in boxes:
                first_seen.setdefault(tid, now)
            for tid in list(first_seen):
                if tid not in boxes:
                    del first_seen[tid]

            zones_of = events.zones_by_who()
            items = []
            for tid, box in boxes.items():
                ident = ident_of(tid)
                who = ident if ident is not None else f"T{tid}"
                if labels[tid] == "person":
                    items.append(Person(tid, box, ident[1] if ident else None, label_of(tid),
                                        ids.progress(tid), first_seen[tid], zones_of.get(who, []),
                                        ids.similarity_of(tid), hint=ids.hint_of(tid)))
                else:
                    items.append(Person(tid, box, None, label_of(tid), oids.progress(tid), first_seen[tid],
                                        zones_of.get(who, []), oids.similarity_of(tid), kind="object",
                                        cls=labels[tid], oid=ident[1] if ident else None,
                                        hint=oids.hint_of(tid), enroll_max=OBJ_ENROLL_AFTER))
            # people first, then objects; known before unknown; oldest first
            items.sort(key=lambda p: (p.kind != "person", p.ident is None, p.since))

            if lock_ident is not None:
                t_label = db.label(lock_ident[1]) if lock_ident[0] == "P" else odb.label(lock_ident[1])
            elif lock.target_id is not None and lock.target_id in boxes:
                t_label = label_of(lock.target_id)
            else:
                t_label = None
            self.snapshot = Snapshot(
                frame_id=fid, ts=frame_ts, frame_shape=frame.shape[:2], people=items, faces=faces,
                target_tid=lock.target_id,
                target_pid=lock_ident[1] if lock_ident and lock_ident[0] == "P" else None,
                target_ident=lock_ident, target_label=t_label,
                target_status=None if status is None else ("TRACKING" if "TRACKING" in status else "LOST"),
                target_lost_frames=lock.lost_frames, target_since=lock_since,
                occupied_zones=events.occupied_zones(), events=list(events.log)[-7:],
                alert=alert, ai_fps=fps.update(), latency_ms=(time.perf_counter() - t0) * 1000,
                known=len(db.names), known_objects=len(odb.info), device=self.device,
            )
            self.frames_done += 1
            if self.on_snapshot:
                self.on_snapshot(self.snapshot)


__all__ = ["Pipeline", "Snapshot", "Person", "ENROLL_AFTER"]
