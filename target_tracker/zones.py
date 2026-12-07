"""Polygon zones drawn with the mouse, saved to zones.json, plus enter/exit detection."""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Zone:
    name: str
    points: list[tuple[int, int]]

    def contains(self, pt: tuple[int, int]) -> bool:
        poly = np.array(self.points, dtype=np.int32)
        return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


@dataclass
class ZoneEditor:
    """Press z to start drawing; each left click adds a corner; z/Enter finishes."""
    active: bool = False
    points: list[tuple[int, int]] = field(default_factory=list)

    def start(self):
        self.active, self.points = True, []

    def add(self, x: int, y: int):
        self.points.append((x, y))

    def finish(self, existing: list[Zone]) -> Zone | None:
        self.active = False
        if len(self.points) < 3:
            log.info("Zone needs at least 3 corners, cancelled.")
            return None
        zone = Zone(f"Zone {len(existing) + 1}", list(self.points))
        self.points = []
        return zone


def load_zones(path: str) -> list[Zone]:
    p = Path(path)
    if not p.exists():
        return []
    return [Zone(z["name"], [tuple(pt) for pt in z["points"]]) for z in json.loads(p.read_text())]


def save_zones(path: str, zones: list[Zone]) -> None:
    Path(path).write_text(json.dumps(
        [{"name": z.name, "points": [list(p) for p in z.points]} for z in zones], indent=2))


def draw_zones(frame, zones: list[Zone], occupied: set[str], editor: ZoneEditor) -> None:
    overlay = frame.copy()
    for z in zones:
        color = (0, 0, 255) if z.name in occupied else (0, 200, 255)
        poly = np.array(z.points, dtype=np.int32)
        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(frame, [poly], True, color, 2)
        cv2.putText(frame, z.name, z.points[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    if editor.active:
        for i, p in enumerate(editor.points):
            cv2.circle(frame, p, 5, (255, 0, 255), -1)
            if i:
                cv2.line(frame, editor.points[i - 1], p, (255, 0, 255), 2)
