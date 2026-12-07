"""Step 4: detect -> track -> RECOGNIZE, with a persistent face database.

- People are detected (YOLO) and tracked (ByteTrack + stable ID layer, from step 3).
- Faces inside each tracked person are embedded (SFace) and matched to faces.db.
- An unknown face is watched for a few frames, then enrolled as a NEW person.
- A known face always gets the SAME person number, even after a restart.
- The target lock follows the PERSON, so it survives leaving the frame.

Keys:  q = quit   c = clear target   t = trails   f = face boxes
       n = name the locked target (type the name in the terminal)
Mouse: left click on a person = lock as target
"""
import argparse
from collections import defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

from face_db import MATCH_MARGIN, MATCH_THRESHOLD, FaceDB
from gallery import mean_vec
from face_engine import FaceEngine
from step3_track import TRAIL_LEN, StableIDMapper, TargetLock, color_for_id, pick_device
from utils import FPSCounter, draw_label, open_camera

WINDOW = "Step 4 - Recognition"
MIN_FACE_PX = 44          # smaller faces are too blurry to embed reliably
MIN_FACE_SCORE = 0.80
SAMPLE_EVERY = 2          # frames between samples of an UNKNOWN face
RECHECK_EVERY = 10        # frames between re-verifications of a KNOWN track
DECIDE_AFTER = 3          # samples averaged before trying to recognize
ENROLL_AFTER = 6          # samples before a clearly-new face becomes a new person
MAX_PENDING = 16          # unsure faces: collect up to this many, then decide
UNSURE_BELOW = 0.28       # averaged score below this = clearly a new person
FALLBACK_SCORE = 0.34     # after MAX_PENDING, accept a match this good (with margin)
SWITCH_AFTER = 3          # consecutive contradicting checks before changing identity
NO_FACE_HINT_AFTER = 20   # frames without a face before showing "no face visible"
FORGET_TRACK_AFTER = 300  # frames before an unseen track's state is dropped


@dataclass
class TrackIdentity:
    person_id: int | None = None
    pending: list = field(default_factory=list)      # samples while unknown
    recent: deque = field(default_factory=lambda: deque(maxlen=3))  # samples while known
    last_check: int = -10**9
    last_frame: int = 0
    last_face_frame: int = 0
    conflicts: int = 0
    similarity: float = 0.0
    hint: str | None = None


class IdentityManager:
    """Attaches a database person ID to each tracked stable ID.

    Decisions use the AVERAGE of several face samples (one bad frame can't decide),
    a margin over the second-best person, and a 'not sure yet -> keep looking' zone,
    so a known person is not enrolled again and two people are not confused.
    """

    def __init__(self, db: FaceDB, engine: FaceEngine, on_face=None):
        self.db, self.engine = db, engine
        self.states: dict[int, TrackIdentity] = {}
        self.on_face = on_face  # optional callback(person_id, frame, face_row) after a good match

    def _assign(self, st: TrackIdentity, pid: int, sim: float | None = None) -> None:
        st.person_id, st.conflicts = pid, 0
        st.similarity = sim if sim is not None else 1.0
        st.pending.clear()
        st.recent.clear()
        st.hint = None
        self.db.log_sighting(pid)
        extra = f" (score {sim:.2f})" if sim is not None else ""
        print(f"Recognized {self.db.label(pid)}{extra}")

    @staticmethod
    def _owner(face, boxes) -> int | None:
        """Smallest tracked box that contains the face center."""
        cx, cy = face[0] + face[2] / 2, face[1] + face[3] / 2
        hits = [(tid, (x2 - x1) * (y2 - y1)) for tid, (x1, y1, x2, y2) in boxes.items()
                if x1 <= cx <= x2 and y1 <= cy <= y2]
        return min(hits, key=lambda h: h[1])[0] if hits else None

    def _decide_unknown(self, st: TrackIdentity, frame, face) -> None:
        q = mean_vec(st.pending[-8:])
        pid, score, margin = self.db.rank(q)
        n = len(st.pending)
        confident = pid is not None and score >= MATCH_THRESHOLD and margin >= MATCH_MARGIN
        if n >= DECIDE_AFTER and confident:
            self._assign(st, pid, score)
            if self.on_face:
                self.on_face(pid, frame, face)
            return
        if n < ENROLL_AFTER:
            return
        if score < UNSURE_BELOW or n >= MAX_PENDING:
            if n >= MAX_PENDING and pid is not None and score >= FALLBACK_SCORE and margin >= MATCH_MARGIN:
                self._assign(st, pid, score)
            else:
                new_pid = self.db.enroll(st.pending)
                print(f"NEW person enrolled: #{new_pid}")
                self._assign(st, new_pid)
            if self.on_face:
                self.on_face(st.person_id, frame, face)
        else:
            st.hint = "verifying identity..."

    def update(self, frame, frame_idx: int, boxes: dict) -> np.ndarray:
        faces = self.engine.detect(frame)
        used: set[int] = set()
        for face in sorted(faces, key=lambda f: -f[2] * f[3]):  # biggest faces first
            tid = self._owner(face, boxes)
            if tid is None or tid in used:
                continue
            used.add(tid)
            st = self.states.setdefault(tid, TrackIdentity())
            st.last_frame = st.last_face_frame = frame_idx
            if face[2] < MIN_FACE_PX:
                st.hint = "come closer"
                continue
            if face[14] < MIN_FACE_SCORE:
                st.hint = "face the camera"
                continue
            every = SAMPLE_EVERY if st.person_id is None else RECHECK_EVERY
            if frame_idx - st.last_check < every:
                continue
            st.last_check = frame_idx
            emb = self.engine.embed(frame, face)
            if st.hint in ("come closer", "face the camera", "no face visible"):
                st.hint = None

            if st.person_id is None:
                st.pending.append(emb)
                self._decide_unknown(st, frame, face)
                continue

            st.recent.append(emb)
            pid, score, margin = self.db.rank(mean_vec(st.recent))
            if pid == st.person_id:
                st.conflicts = 0
                st.similarity = 0.6 * st.similarity + 0.4 * score
                self.db.learn(pid, emb)          # gated: only confident samples are stored
                if self.on_face:
                    self.on_face(pid, frame, face)   # chance to store a better photo
            elif pid is not None and score >= MATCH_THRESHOLD and margin >= MATCH_MARGIN:
                st.conflicts += 1
                if st.conflicts >= SWITCH_AFTER:
                    print(f"Track T{tid}: identity corrected {self.db.label(st.person_id)} -> ", end="")
                    self._assign(st, pid, score)

        for tid in boxes:  # keep states of visible tracks alive even without a face
            st = self.states.setdefault(tid, TrackIdentity(last_face_frame=frame_idx))
            st.last_frame = frame_idx
            if frame_idx - st.last_face_frame > NO_FACE_HINT_AFTER:
                st.hint = "no face visible"
        for tid, st in list(self.states.items()):
            if frame_idx - st.last_frame > FORGET_TRACK_AFTER:
                del self.states[tid]
        return faces

    def forget_missing_persons(self) -> None:
        """After a delete/merge in the dashboard: re-recognize tracks whose person is gone."""
        for st in self.states.values():
            if st.person_id is not None and st.person_id not in self.db.names:
                st.person_id, st.conflicts = None, 0
                st.pending.clear()

    def person_of(self, tid: int) -> int | None:
        st = self.states.get(tid)
        return st.person_id if st else None

    def similarity_of(self, tid: int) -> float:
        st = self.states.get(tid)
        return st.similarity if st and st.person_id is not None else 0.0

    def hint_of(self, tid: int) -> str | None:
        st = self.states.get(tid)
        return st.hint if st else None

    def progress(self, tid: int) -> int:
        st = self.states.get(tid)
        return min(len(st.pending), ENROLL_AFTER) if st else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect + track + recognize with a face database")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--tracker", default="tracker.yaml")
    parser.add_argument("--db", default="faces.db")
    args = parser.parse_args()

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
