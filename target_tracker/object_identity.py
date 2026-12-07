"""Gives every tracked NON-person object a persistent ID (O1, O2 ...), like faces do for people.

Unknown object: a few appearance samples (spread over time) are averaged and matched
against remembered objects of the same class. Clearly new -> enrolled; unsure -> keep looking.
Also keeps the sharpest, biggest crop of each object as its photo.
"""
import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from .gallery import mean_vec
from .object_db import MATCH_MARGIN, MATCH_THRESHOLD, UNSURE_BELOW, ObjectDB
from .object_engine import ObjectEngine

log = logging.getLogger(__name__)

MIN_SIDE_PX = 36          # smaller boxes are too tiny to fingerprint
SAMPLE_EVERY = 4          # frames between samples of an unknown object
RECHECK_EVERY = 20        # frames between re-verifications of a known object
DECIDE_AFTER = 3
ENROLL_AFTER = 4
MAX_PENDING = 10
SWITCH_AFTER = 3
MAX_EMBEDS_PER_FRAME = 2  # keep the AI thread fast with many objects in view
FORGET_TRACK_AFTER = 300
PHOTO_IMPROVE_BY = 1.15


@dataclass
class ObjTrack:
    cls: str
    object_id: int | None = None
    pending: list = field(default_factory=list)
    recent: deque = field(default_factory=lambda: deque(maxlen=3))
    last_check: int = -10**9
    last_frame: int = 0
    conflicts: int = 0
    similarity: float = 0.0
    hint: str | None = None


class ObjectIdentityManager:
    def __init__(self, db: ObjectDB, engine: ObjectEngine, photos_dir: Path):
        self.db, self.engine = db, engine
        self.photos_dir = photos_dir
        self.photos_dir.mkdir(exist_ok=True)
        self.photo_quality: dict[int, float] = {}
        self.states: dict[int, ObjTrack] = {}
        self._rr = 0   # round-robin start so every object gets its turn

    def _photo(self, oid: int, frame, box) -> None:
        x1, y1, x2, y2 = box
        q = ((x2 - x1) * (y2 - y1)) ** 0.5 * min(1.0, ObjectEngine.sharpness(frame, box) / 200) ** 0.5
        path = self.photos_dir / f"{oid}.jpg"
        if path.exists() and q < self.photo_quality.get(oid, 0) * PHOTO_IMPROVE_BY:
            return
        crop = ObjectEngine.crop(frame, box, 0.08)
        if crop.size == 0:
            return
        h, w = crop.shape[:2]
        side = max(h, w)
        sq = cv2.copyMakeBorder(crop, (side - h) // 2, side - h - (side - h) // 2,
                                (side - w) // 2, side - w - (side - w) // 2, cv2.BORDER_REPLICATE)
        tmp = self.photos_dir / f".{oid}.tmp.jpg"
        cv2.imwrite(str(tmp), cv2.resize(sq, (256, 256), interpolation=cv2.INTER_AREA))
        tmp.replace(path)
        self.photo_quality[oid] = q

    def _assign(self, st: ObjTrack, oid: int, score: float | None, frame, box) -> None:
        st.object_id, st.conflicts, st.hint = oid, 0, None
        st.similarity = score if score is not None else 1.0
        st.pending.clear()
        st.recent.clear()
        self.db.seen(oid)
        self._photo(oid, frame, box)
        log.info("Recognized %s%s", self.db.label(oid), f" (score {score:.2f})" if score else "")

    def update(self, frame, frame_idx: int, boxes: dict, labels: dict) -> None:
        tids = list(boxes)
        if tids:
            self._rr = (self._rr + 1) % len(tids)
            tids = tids[self._rr:] + tids[:self._rr]
        budget = MAX_EMBEDS_PER_FRAME
        for tid in tids:
            box = boxes[tid]
            st = self.states.get(tid)
            if st is None or st.cls != labels[tid]:
                st = self.states[tid] = ObjTrack(labels[tid])
            st.last_frame = frame_idx
            x1, y1, x2, y2 = box
            if min(x2 - x1, y2 - y1) < MIN_SIDE_PX:
                st.hint = "too small"
                continue
            every = SAMPLE_EVERY if st.object_id is None else RECHECK_EVERY
            if budget <= 0 or frame_idx - st.last_check < every:
                continue
            emb = self.engine.embed(frame, box)
            if emb is None:
                continue
            budget -= 1
            st.last_check = frame_idx
            if st.hint == "too small":
                st.hint = None

            if st.object_id is None:
                st.pending.append(emb)
                oid, score, margin = self.db.rank(mean_vec(st.pending[-6:]), st.cls)
                n = len(st.pending)
                if n >= DECIDE_AFTER and oid is not None and score >= MATCH_THRESHOLD and margin >= MATCH_MARGIN:
                    self._assign(st, oid, score, frame, box)
                elif n >= ENROLL_AFTER and (score < UNSURE_BELOW or n >= MAX_PENDING):
                    new = self.db.enroll(st.cls, st.pending)
                    log.info(f"NEW object remembered: {self.db.label(new)}")
                    self._assign(st, new, None, frame, box)
                elif n >= ENROLL_AFTER:
                    st.hint = "verifying..."
                continue

            st.recent.append(emb)
            oid, score, margin = self.db.rank(mean_vec(st.recent), st.cls)
            if oid == st.object_id:
                st.conflicts = 0
                st.similarity = 0.6 * st.similarity + 0.4 * score
                self.db.learn(oid, emb, st.cls)
                self._photo(oid, frame, box)
            elif oid is not None and score >= MATCH_THRESHOLD and margin >= MATCH_MARGIN:
                st.conflicts += 1
                if st.conflicts >= SWITCH_AFTER:
                    self._assign(st, oid, score, frame, box)

        for tid, st in list(self.states.items()):
            if frame_idx - st.last_frame > FORGET_TRACK_AFTER:
                del self.states[tid]

    def forget_missing(self) -> None:
        for st in self.states.values():
            if st.object_id is not None and st.object_id not in self.db.info:
                st.object_id = None
                st.pending.clear()

    def object_of(self, tid):
        st = self.states.get(tid)
        return st.object_id if st else None

    def similarity_of(self, tid) -> float:
        st = self.states.get(tid)
        return st.similarity if st and st.object_id is not None else 0.0

    def progress(self, tid) -> int:
        st = self.states.get(tid)
        return min(len(st.pending), ENROLL_AFTER) if st else 0

    def hint_of(self, tid):
        st = self.states.get(tid)
        return st.hint if st else None
