"""Turns per-frame tracking results into events: what entered/left the view and the zones.

'who' is an identity key: ("P", person_id), ("O", object_id), or "T<track>" while unknown.
"""
import logging
import time
from collections import deque

from .face_db import FaceDB
from .zones import Zone

log = logging.getLogger(__name__)

EXIT_AFTER = 45        # frames something must be gone before an 'exit' is logged (~3 s)
ZONE_EXIT_AFTER = 15   # frames outside a zone before 'zone_exit' (debounces jitter)


class EventTracker:
    def __init__(self, db: FaceDB):
        self.db = db
        self.visible: dict[tuple, int] = {}                 # identity -> last frame seen
        self.labels: dict[object, str] = {}
        self.in_zone: dict[tuple[object, str], int] = {}    # (who, zone) -> last frame inside
        self.log: deque = deque(maxlen=50)                  # (time, kind, text) for the UI

    def _emit(self, kind: str, text: str) -> None:
        self.log.append((time.time(), kind, text))
        log.info(f"[{kind.upper()}] {text}")
    def _store(self, kind, who, tid=None, zone=None):
        pid = who[1] if isinstance(who, tuple) and who[0] == "P" and who[1] in self.db.names else None
        self.db.log_event(kind, pid, tid, zone, self.labels.get(who, str(who)))

    def update(self, frame_idx: int, boxes: dict, ident_of, label_of, zones: list[Zone]) -> list[str]:
        """Returns alert messages for zone entries in this frame."""
        alerts: list[str] = []

        # --- view enter / exit (identified things only) ---
        for tid in boxes:
            ident = ident_of(tid)
            if ident is None:
                continue
            self.labels[ident] = label_of(tid)
            if ident not in self.visible:
                self._store("enter", ident, tid)
                self._emit("enter", f"{self.labels[ident]} entered the view")
            self.visible[ident] = frame_idx

        # --- zones (everything, known or not) ---
        for tid in boxes:   # an unknown track that just got identified keeps its zone state
            ident = ident_of(tid)
            if ident is None:
                continue
            for key in [k for k in self.in_zone if k[0] == f"T{tid}"]:
                self.in_zone[(ident, key[1])] = self.in_zone.pop(key)

        for tid, (x1, y1, x2, y2) in boxes.items():
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            ident = ident_of(tid)
            who = ident if ident is not None else f"T{tid}"
            self.labels[who] = label_of(tid)
            for z in zones:
                if not z.contains(center):
                    continue
                key = (who, z.name)
                if key not in self.in_zone:
                    self._store("zone_enter", who, tid, z.name)
                    msg = f"{self.labels[who]} entered {z.name}"
                    self._emit("zone_enter", msg)
                    alerts.append(msg)
                self.in_zone[key] = frame_idx
        for (who, zname), last in list(self.in_zone.items()):
            if frame_idx - last > ZONE_EXIT_AFTER:
                self._store("zone_exit", who, zone=zname)
                self._emit("zone_exit", f"{self.labels.get(who, who)} left {zname}")
                del self.in_zone[(who, zname)]

        # leaving the view is logged after leaving any zone
        for ident, last in list(self.visible.items()):
            if frame_idx - last > EXIT_AFTER:
                self._store("exit", ident)
                self._emit("exit", f"{self.labels.get(ident, ident)} left the view")
                del self.visible[ident]
        return alerts

    def zones_by_who(self) -> dict:
        out: dict = {}
        for who, zname in self.in_zone:
            out.setdefault(who, []).append(zname)
        return out

    def occupied_zones(self) -> set[str]:
        return {zname for (_, zname) in self.in_zone}
