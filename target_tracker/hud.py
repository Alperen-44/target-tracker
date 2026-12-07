"""Heads-up display: video + overlays + sidebar + event strip, drawn at camera speed.

Smoothness:
  * AI results arrive ~15x/s, the screen redraws ~30x/s. Every box has a small motion
    model (position + velocity): between AI updates it is PREDICTED forward, and the
    drawn box follows the prediction with a time-based exponential filter.
  * Boxes fade/zoom in when they appear and fade out when they disappear.
  * All lines/circles are drawn with sub-pixel precision (OpenCV 'shift'), so slow
    motion does not jump pixel by pixel.
Text is drawn with Pillow (anti-aliased, supports Turkish characters).
"""
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .tracking import color_for_id

# ---------- layout ----------
VIDEO_W, VIDEO_H = 1024, 576
SIDE_W, BOTTOM_H = 352, 176
W, H = VIDEO_W + SIDE_W, VIDEO_H + BOTTOM_H

# ---------- palette (BGR) ----------
BG = (22, 18, 15)
PANEL = (32, 27, 23)
CARD = (43, 37, 32)
CARD_HI = (54, 47, 41)
LINE = (68, 59, 52)
TEXT = (242, 238, 235)
MUTED = (160, 146, 138)
FAINT = (110, 100, 94)
ACCENT = (255, 150, 80)
GREEN = (130, 210, 70)
RED = (80, 80, 255)
AMBER = (40, 190, 255)
GRAY = (175, 175, 175)
KIND_COLORS = {"enter": GREEN, "exit": MUTED, "zone_enter": RED, "zone_exit": AMBER}

# ---------- motion ----------
FOLLOW_TAU = 0.06      # s, how fast the drawn box catches the predicted box
PREDICT_MAX = 0.12     # s, max look-ahead between AI updates
APPEAR_T, VANISH_T = 0.25, 0.35
TRAIL_SECONDS = 1.0

SHIFT = 4
FX = 1 << SHIFT

_FONT_PATHS = {
    False: ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    True: ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
           "C:/Windows/Fonts/segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}


# =====================================================================================
# helpers
# =====================================================================================
def _load_font(size: int, bold: bool):
    for path in _FONT_PATHS[bold]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def mmss(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def mix(a, b, t: float):
    """Blend two BGR colors (t=0 -> a, t=1 -> b)."""
    t = float(np.clip(t, 0, 1))
    return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))


def P(x, y):
    """Float point -> fixed-point point for sub-pixel drawing."""
    return int(round(x * FX)), int(round(y * FX))


def sline(img, p1, p2, color, t=1):
    cv2.line(img, P(*p1), P(*p2), color, t, cv2.LINE_AA, SHIFT)


def scircle(img, c, r, color, t=1):
    cv2.circle(img, P(*c), int(round(r * FX)), color, t, cv2.LINE_AA, SHIFT)


def sarc(img, c, r, start, end, color, t=1):
    cv2.ellipse(img, P(*c), (int(round(r * FX)),) * 2, 0, start, end, color, t, cv2.LINE_AA, SHIFT)


def rrect(img, x1, y1, x2, y2, r, color, alpha=1.0, thickness=-1):
    """Rounded rectangle, optionally transparent. thickness=-1 -> filled."""
    H_, W_ = img.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W_, int(x2)), min(H_, int(y2))
    if x2 <= x1 or y2 <= y1 or alpha <= 0:
        return
    sub = img[y1:y2, x1:x2]
    ov = sub.copy() if alpha < 1 else sub
    w, h = x2 - x1, y2 - y1
    r = int(max(0, min(r, w // 2, h // 2)))
    if thickness < 0:
        cv2.rectangle(ov, (r, 0), (w - r - 1, h - 1), color, -1)
        cv2.rectangle(ov, (0, r), (w - 1, h - r - 1), color, -1)
        for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
            cv2.circle(ov, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        t = thickness
        cv2.line(ov, (r, 0), (w - r - 1, 0), color, t, cv2.LINE_AA)
        cv2.line(ov, (r, h - 1), (w - r - 1, h - 1), color, t, cv2.LINE_AA)
        cv2.line(ov, (0, r), (0, h - r - 1), color, t, cv2.LINE_AA)
        cv2.line(ov, (w - 1, r), (w - 1, h - r - 1), color, t, cv2.LINE_AA)
        for (cx, cy), a in (((r, r), 180), ((w - r - 1, r), 270), ((r, h - r - 1), 90), ((w - r - 1, h - r - 1), 0)):
            cv2.ellipse(ov, (cx, cy), (r, r), a, 0, 90, color, t, cv2.LINE_AA)
    if alpha < 1:
        cv2.addWeighted(ov, alpha, sub, 1 - alpha, 0, sub)


def ease_out(t: float) -> float:
    t = float(np.clip(t, 0, 1))
    return 1 - (1 - t) ** 3


# =====================================================================================
# motion models
# =====================================================================================
class MotionBox:
    """Position + velocity of one tracked box, in camera-frame pixels."""

    def __init__(self, box, ts, now):
        self.obs = np.array(box, np.float32)
        self.obs_t = ts
        self.vel = np.zeros(4, np.float32)
        self.pos = self.obs.copy()
        self.born, self.dead_at = now, None
        self.trail: deque = deque()

    def observe(self, box, ts):
        box = np.array(box, np.float32)
        dt = ts - self.obs_t
        if dt > 1e-3:
            v = np.clip((box - self.obs) / dt, -2500, 2500)
            self.vel = 0.5 * self.vel + 0.5 * v
        self.obs, self.obs_t = box, ts
        self.dead_at = None

    def step(self, now, dt):
        ahead = float(np.clip(now - self.obs_t, 0, PREDICT_MAX))
        pred = self.obs + self.vel * ahead
        self.pos += (pred - self.pos) * (1 - math.exp(-dt / FOLLOW_TAU))
        if now - self.obs_t > 0.3:            # no fresh data -> stop drifting
            self.vel *= 0.8


class FaceSmoother:
    """Matches faces between AI updates by nearest center and smooths them."""

    def __init__(self):
        self.items: list[list] = []   # [pos(np 4), target(np 4)]

    def update(self, faces):
        new = []
        for f in faces:
            tgt = np.array(f[:4], np.float32)
            c = tgt[:2] + tgt[2:] / 2
            best, bd = None, float(tgt[2])
            for it in self.items:
                d = float(np.linalg.norm(it[0][:2] + it[0][2:] / 2 - c))
                if d < bd:
                    best, bd = it, d
            new.append([best[0] if best is not None else tgt.copy(), tgt])
        self.items = new

    def step(self, dt):
        a = 1 - math.exp(-dt / FOLLOW_TAU)
        for it in self.items:
            it[0] += (it[1] - it[0]) * a
        return [it[0] for it in self.items]


# =====================================================================================
# HUD
# =====================================================================================
class HUD:
    def __init__(self, faces_dir: Path, objects_dir: Path | None = None):
        self.faces_dir = faces_dir
        self.objects_dir = objects_dir or faces_dir.parent / "objects"
        self.fonts = {}
        self._texts: list = []
        self.boxes: dict[int, MotionBox] = {}
        self.faces = FaceSmoother()
        self.last_snap_id = -1
        self.last_render = time.time()
        self.hist = {k: deque(maxlen=48) for k in ("video", "ai", "lat")}
        self._hist_t = 0.0
        self._thumb_cache: dict = {}
        self.scale, self.ox, self.oy, self.vw, self.vh = 1.0, 0, 0, VIDEO_W, VIDEO_H

    # ---------- text ----------
    def font(self, size: int, bold: bool = False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = _load_font(size, bold)
        return self.fonts[key]

    def text(self, x, y, s, size=13, color=TEXT, bold=False, anchor="la"):
        self._texts.append((int(round(x)), int(round(y)), str(s), self.font(size, bold), color, anchor))

    def tw(self, s, size=13, bold=False) -> int:
        left, _, right, _ = self.font(size, bold).getbbox(str(s))
        return right - left

    def fit(self, s: str, size: int, bold: bool, max_w: int) -> str:
        if self.tw(s, size, bold) <= max_w:
            return s
        while s and self.tw(s + "…", size, bold) > max_w:
            s = s[:-1]
        return s + "…"

    def _flush_text(self, canvas) -> np.ndarray:
        img = Image.fromarray(canvas)
        d = ImageDraw.Draw(img)
        for x, y, s, f, color, anchor in self._texts:
            d.text((x, y), s, font=f, fill=color, anchor=anchor)
        self._texts = []
        return np.array(img)

    # ---------- coordinates ----------
    def _layout(self, frame_shape):
        fh, fw = frame_shape[:2]
        s = min(VIDEO_W / fw, VIDEO_H / fh)
        self.vw, self.vh = int(fw * s), int(fh * s)
        self.ox, self.oy = (VIDEO_W - self.vw) // 2, (VIDEO_H - self.vh) // 2
        self.scale = s

    def v(self, x, y):
        """Camera-frame point -> video-area point (float)."""
        return x * self.scale + self.ox, y * self.scale + self.oy

    def to_frame(self, x, y):
        """Window pixel -> camera frame pixel (None if outside the video)."""
        if not (self.ox <= x < self.ox + self.vw and self.oy <= y < self.oy + self.vh):
            return None
        return int((x - self.ox) / self.scale), int((y - self.oy) / self.scale)

    # ---------- thumbnails ----------
    def _thumb_path(self, p) -> Path | None:
        if p is None:
            return None
        if p.pid is not None:
            return self.faces_dir / f"{p.pid}.jpg"
        if p.oid is not None:
            return self.objects_dir / f"{p.oid}.jpg"
        return None

    def _round_thumb(self, path: Path | None, size: int, ring, bg):
        """Circular photo, re-read when the file changes (better photo saved)."""
        if path is None:
            return None
        now = time.time()
        meta = self._thumb_cache.get(("m", path))
        if meta is None or now - meta[0] > 1.0:
            mtime = path.stat().st_mtime if path.exists() else 0
            meta = (now, mtime)
            self._thumb_cache[("m", path)] = meta
        key = (path, meta[1], size, ring, bg)
        if key in self._thumb_cache:
            return self._thumb_cache[key]
        img = cv2.imread(str(path)) if meta[1] else None
        if img is None:
            return None
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        k = 4
        mask = np.zeros((size * k, size * k), np.uint8)
        cv2.circle(mask, (size * k // 2, size * k // 2), size * k // 2 - k, 255, -1, cv2.LINE_AA)
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
        out = (img * mask + np.array(bg, np.float32) * (1 - mask)).astype(np.uint8)
        scircle(out, (size / 2 - 0.5, size / 2 - 0.5), size / 2 - 1, ring, 2)
        self._thumb_cache[key] = out
        return out

    # =================================================================================
    def render(self, frame, snap, zones, editor, cam_fps, show_trails=True, show_faces=True,
               ready=True) -> np.ndarray:
        now = time.time()
        dt = float(np.clip(now - self.last_render, 1e-3, 0.1))
        self.last_render = now
        self._layout(frame.shape)

        if now - self._hist_t > 0.2:
            self._hist_t = now
            self.hist["video"].append(cam_fps)
            self.hist["ai"].append(snap.ai_fps)
            self.hist["lat"].append(snap.latency_ms)

        # new AI result -> feed motion models
        if snap.frame_id != self.last_snap_id:
            self.last_snap_id = snap.frame_id
            alive = set()
            for p in snap.people:
                alive.add(p.tid)
                mb = self.boxes.get(p.tid)
                if mb is None:
                    self.boxes[p.tid] = MotionBox(p.box, snap.ts, now)
                else:
                    mb.observe(p.box, snap.ts)
            for tid, mb in self.boxes.items():
                if tid not in alive and mb.dead_at is None:
                    mb.dead_at, mb.vel[:] = now, 0
            self.faces.update(snap.faces)
        for tid in [t for t, mb in self.boxes.items() if mb.dead_at and now - mb.dead_at > VANISH_T]:
            del self.boxes[tid]
        for mb in self.boxes.values():
            mb.step(now, dt)
            c = self.v((mb.pos[0] + mb.pos[2]) / 2, (mb.pos[1] + mb.pos[3]) / 2)
            if mb.dead_at is None:
                mb.trail.append((now, c))
            while mb.trail and now - mb.trail[0][0] > TRAIL_SECONDS:
                mb.trail.popleft()

        canvas = np.full((H, W, 3), BG, dtype=np.uint8)
        canvas[self.oy:self.oy + self.vh, self.ox:self.ox + self.vw] = cv2.resize(
            frame, (self.vw, self.vh), interpolation=cv2.INTER_AREA)
        video = canvas[:VIDEO_H, :VIDEO_W]

        self._draw_zones(video, zones, snap.occupied_zones, editor, now)
        if show_trails:
            self._draw_trails(video, snap, now)
        people = {p.tid: p for p in snap.people}
        target_pos = self._draw_boxes(video, people, snap, now)
        if show_faces:
            for f in self.faces.step(dt):
                self._face_brackets(video, f)
        self._draw_video_hud(video, snap, editor, now, ready)
        self._draw_sidebar(canvas, frame, snap, zones, target_pos, cam_fps, now, ready)
        self._draw_events(canvas, snap, now)
        return self._flush_text(canvas)

    # =================================================================================
    # video layer
    # =================================================================================
    def _draw_zones(self, video, zones, occupied, editor, now):
        if zones:
            ov = video.copy()
            for z in zones:
                pts = np.array([P(*self.v(*p)) for p in z.points], np.int32)
                occ = z.name in occupied
                cv2.fillPoly(ov, [pts], RED if occ else AMBER, cv2.LINE_AA, SHIFT)
            pulse = 0.14 + (0.08 * (0.5 + 0.5 * math.sin(now * 5)) if occupied else 0)
            cv2.addWeighted(ov, pulse, video, 1 - pulse, 0, video)
            for z in zones:
                pts = np.array([P(*self.v(*p)) for p in z.points], np.int32)
                occ = z.name in occupied
                color = RED if occ else AMBER
                cv2.polylines(video, [pts], True, color, 2, cv2.LINE_AA, SHIFT)
                x, y = (pts.min(axis=0) / FX).astype(int)
                tag = f"{z.name} · {'OCCUPIED' if occ else 'clear'}"
                rrect(video, x + 6, y + 6, x + 20 + self.tw(tag, 12, True), y + 28, 7, color, 0.9)
                self.text(x + 13, y + 17, tag, 12, BG, True, "lm")
        if editor.active and editor.points:
            pts = [self.v(*p) for p in editor.points]
            for i, p in enumerate(pts):
                scircle(video, p, 5, (255, 0, 255), -1)
                if i:
                    sline(video, pts[i - 1], p, (255, 0, 255), 2)
            if len(pts) > 2:
                sline(video, pts[-1], pts[0], (200, 0, 200), 1)

    def _color(self, p, snap):
        if p is not None and p.tid == snap.target_tid:
            return RED
        if p is not None and p.pid:
            return color_for_id(p.pid)
        if p is not None and p.oid:
            return color_for_id(p.oid * 5 + 2)
        return GRAY

    def _draw_trails(self, video, snap, now):
        layer = video.copy()
        drew = False
        for tid, mb in self.boxes.items():
            pts = list(mb.trail)
            if len(pts) < 3:
                continue
            color = RED if tid == snap.target_tid else GRAY
            for p in snap.people:
                if p.tid == tid:
                    color = self._color(p, snap)
            n = len(pts)
            for i in range(1, n):
                age = (now - pts[i][0]) / TRAIL_SECONDS
                sline(layer, pts[i - 1][1], pts[i][1], mix(color, BG, age * 0.6), max(1, int(4 * (1 - age))))
            drew = True
        if drew:
            cv2.addWeighted(layer, 0.75, video, 0.25, 0, video)

    def _draw_boxes(self, video, people, snap, now):
        target_pos = None
        for tid, mb in sorted(self.boxes.items(), key=lambda kv: kv[0] == snap.target_tid):
            p = people.get(tid)
            alpha = ease_out((now - mb.born) / APPEAR_T)
            if mb.dead_at is not None:
                alpha *= 1 - (now - mb.dead_at) / VANISH_T
            if alpha <= 0.02:
                continue
            x1, y1, x2, y2 = mb.pos
            if tid == snap.target_tid:
                target_pos = mb.pos.copy()
            grow = 1 + 0.18 * (1 - ease_out((now - mb.born) / APPEAR_T))   # zoom-in on appear
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            hw, hh = (x2 - x1) / 2 * grow, (y2 - y1) / 2 * grow
            a1, b1 = self.v(cx - hw, cy - hh)
            a2, b2 = self.v(cx + hw, cy + hh)

            target = draw_on = video
            if alpha < 0.98:
                draw_on = video.copy()
            self._box_graphics(draw_on, a1, b1, a2, b2, p, snap, now, alpha >= 0.6)
            if draw_on is not video:
                cv2.addWeighted(draw_on, alpha, target, 1 - alpha, 0, target)
        return target_pos

    def _box_graphics(self, img, x1, y1, x2, y2, p, snap, now, with_text):
        is_target = p is not None and p.tid == snap.target_tid
        color = self._color(p, snap)
        dim = mix(color, BG, 0.45)
        w, h = x2 - x1, y2 - y1

        # thin outline + thick corner brackets
        for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
            sline(img, a, b, dim, 1)
        L = float(np.clip(min(w, h) * 0.17, 12, 44))
        t = 3 if is_target else 2
        for (ax, ay), (dx, dy) in (((x1, y1), (1, 1)), ((x2, y1), (-1, 1)),
                                   ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))):
            sline(img, (ax, ay), (ax + dx * L, ay), color, t)
            sline(img, (ax, ay), (ax, ay + dy * L), color, t)

        if is_target:  # rotating reticle
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            r = 22 + 2.5 * math.sin(now * 5)
            rot = (now * 120) % 360
            for k in range(4):
                sarc(img, (cx, cy), r, rot + k * 90, rot + k * 90 + 50, RED, 2)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                sline(img, (cx + dx * (r + 4), cy + dy * (r + 4)), (cx + dx * (r + 12), cy + dy * (r + 12)), RED, 2)
            scircle(img, (cx, cy), 2.5, RED, -1)

        if p is None or not with_text:
            return
        title = ("TARGET  " if is_target else "") + p.label
        known = p.ident is not None
        if known:
            sub = (f"{p.cls} · " if p.kind == "object" else "") + \
                  f"T{p.tid} · {mmss(now - p.since)} · match {p.similarity:.2f}"
        else:
            what = "face" if p.kind == "person" else "look"
            sub = f"T{p.tid} · " + (p.hint or f"learning {what} {p.progress}/{p.enroll_max}")
        if p.zones:
            sub += f" · {', '.join(p.zones)}"
        pw = max(self.tw(title, 14, True), self.tw(sub, 11)) + 22
        px = int(np.clip(round(x1), 4, VIDEO_W - pw - 4))          # keep the pill on screen
        py = int(np.clip(round(y1 - 46 if y1 - 46 >= 4 else y1 + 6), 4, VIDEO_H - 52))
        rrect(img, px, py, px + pw, py + 40, 9, color, 0.92)
        rrect(img, px, py, px + 4, py + 40, 2, mix(color, (255, 255, 255), 0.35))
        dark = BG if sum(color) > 380 else TEXT
        self.text(px + 12, py + 13, title, 14, dark, True, "lm")
        self.text(px + 12, py + 30, sub, 11, dark, False, "lm")
        if not known:  # learning progress bar under the pill
            frac = p.progress / p.enroll_max
            rrect(img, px, py + 43, px + pw, py + 47, 2, LINE, 0.9)
            rrect(img, px, py + 43, px + int(pw * frac), py + 47, 2, GREEN)

    def _face_brackets(self, img, f):
        x1, y1 = self.v(f[0], f[1])
        x2, y2 = self.v(f[0] + f[2], f[1] + f[3])
        L = (x2 - x1) * 0.25
        for (ax, ay), (dx, dy) in (((x1, y1), (1, 1)), ((x2, y1), (-1, 1)),
                                   ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))):
            sline(img, (ax, ay), (ax + dx * L, ay), (255, 255, 255), 1)
            sline(img, (ax, ay), (ax, ay + dy * L), (255, 255, 255), 1)

    def _draw_video_hud(self, video, snap, editor, now, ready):
        rrect(video, 12, 12, 168, 40, 9, BG, 0.7)
        pulse = 0.5 + 0.5 * math.sin(now * 4)
        scircle(video, (28, 26), 7 + 3 * pulse, mix(RED, BG, 0.75), -1)
        scircle(video, (28, 26), 5, mix(RED, (120, 120, 255), pulse), -1)
        self.text(42, 26, "LIVE", 13, TEXT, True, "lm")
        self.text(84, 26, time.strftime("%H:%M:%S"), 13, MUTED, False, "lm")

        if not ready:
            cx, cy = VIDEO_W / 2, VIDEO_H / 2
            rrect(video, cx - 160, cy - 30, cx + 160, cy + 30, 12, BG, 0.85)
            rot = (now * 300) % 360
            sarc(video, (cx - 120, cy), 10, rot, rot + 270, ACCENT, 3)
            self.text(cx - 96, cy, "Loading AI models...", 16, TEXT, True, "lm")

        if editor.active:
            msg = f"DRAWING ZONE  ·  click corners ({len(editor.points)})  ·  Z / Enter = finish"
            w = self.tw(msg, 13, True) + 28
            rrect(video, (VIDEO_W - w) // 2, 12, (VIDEO_W + w) // 2, 42, 9, (190, 0, 190), 0.9)
            self.text(VIDEO_W // 2, 27, msg, 13, TEXT, True, "mm")
        elif snap.alert and now - snap.alert[1] < 3.0:
            age = now - snap.alert[1]
            a = ease_out(age / 0.2) * (1.0 if age < 2.2 else (3.0 - age) / 0.8)
            msg = f"ALERT  ·  {snap.alert[0]}"
            w = self.tw(msg, 15, True) + 40
            slide = (1 - ease_out(age / 0.3)) * -30
            rrect(video, (VIDEO_W - w) // 2, 12 + slide, (VIDEO_W + w) // 2, 48 + slide, 11, RED, 0.92 * a)
            if a > 0.5:
                self.text(VIDEO_W // 2, 30 + slide, msg, 15, TEXT, True, "mm")
            border = video.copy()
            cv2.rectangle(border, (0, 0), (VIDEO_W - 1, VIDEO_H - 1), RED, 8)
            k = a * (0.35 + 0.45 * (0.5 + 0.5 * math.sin(now * 9)))
            cv2.addWeighted(border, k, video, 1 - k, 0, video)

    # =================================================================================
    # sidebar
    # =================================================================================
    def _section(self, canvas, x, y, w, title, badge=None):
        self.text(x, y, title, 11, MUTED, True)
        if badge is not None:
            bx = x + self.tw(title, 11, True) + 8
            bw = self.tw(badge, 10, True) + 12
            rrect(canvas, bx, y - 1, bx + bw, y + 15, 7, LINE)
            self.text(bx + bw / 2, y + 7, badge, 10, TEXT, True, "mm")
        cv2.line(canvas, (x + w - 60, y + 7), (x + w, y + 7), LINE, 1)

    def _sparkline(self, canvas, x, y, w, h, values, color):
        vals = list(values)
        if len(vals) < 2:
            return
        lo, hi = min(vals), max(vals)
        rng = max(hi - lo, 1e-6)
        pts = [(x + i * w / (len(vals) - 1), y + h - (v - lo) / rng * h) for i, v in enumerate(vals)]
        poly = np.array([P(*p) for p in pts] + [P(x + w, y + h), P(x, y + h)], np.int32)
        ov = canvas.copy()
        cv2.fillPoly(ov, [poly], color, cv2.LINE_AA, SHIFT)
        x0, y0, x1, y1 = int(x), int(y), int(x + w) + 1, int(y + h) + 1
        cv2.addWeighted(ov[y0:y1, x0:x1], 0.18, canvas[y0:y1, x0:x1], 0.82, 0, canvas[y0:y1, x0:x1])
        for a, b in zip(pts, pts[1:]):
            sline(canvas, a, b, color, 1)
        scircle(canvas, pts[-1], 2, color, -1)

    def _draw_sidebar(self, canvas, frame, snap, zones, target_pos, cam_fps, now, ready):
        x0 = VIDEO_W
        cv2.rectangle(canvas, (x0, 0), (W, H), PANEL, -1)
        cv2.line(canvas, (x0, 0), (x0, H), LINE, 1)
        x, w = x0 + 16, SIDE_W - 32

        # ---- header ----
        lc = (x + 15, 30)
        scircle(canvas, lc, 13, ACCENT, 2)
        scircle(canvas, lc, 4, ACCENT, -1)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sline(canvas, (lc[0] + dx * 9, lc[1] + dy * 9), (lc[0] + dx * 17, lc[1] + dy * 17), ACCENT, 2)
        self.text(x + 40, 22, "TARGET TRACKER", 17, TEXT, True, "lm")
        self.text(x + 40, 40, f"detect · track · recognize · {snap.device.upper()}", 11, MUTED, False, "lm")
        st, sc = ("ONLINE", GREEN) if ready else ("LOADING", AMBER)
        sw = self.tw(st, 10, True) + 26
        rrect(canvas, x + w - sw, 20, x + w, 40, 10, mix(sc, PANEL, 0.75))
        scircle(canvas, (x + w - sw + 10, 30), 3.5, sc, -1)
        self.text(x + w - sw + 18, 30, st, 10, sc, True, "lm")

        # ---- stats ----
        stats = [("VIDEO", f"{cam_fps:.0f}", "fps", self.hist["video"], ACCENT),
                 ("AI", f"{snap.ai_fps:.1f}", "fps", self.hist["ai"], GREEN),
                 ("LATENCY", f"{snap.latency_ms:.0f}", "ms", self.hist["lat"], AMBER),
                 ("REMEMBERED", f"{snap.known}", f"people · {snap.known_objects} obj", None, ACCENT)]
        cw = (w - 8) // 2
        for i, (k, val, unit, hist, color) in enumerate(stats):
            cx, cy = x + (i % 2) * (cw + 8), 62 + (i // 2) * 62
            rrect(canvas, cx, cy, cx + cw, cy + 54, 10, CARD)
            self.text(cx + 12, cy + 10, k, 10, MUTED, True)
            self.text(cx + 12, cy + 26, val, 18, TEXT, True)
            self.text(cx + 14 + self.tw(val, 18, True), cy + 32, unit, 11, MUTED)
            if hist:
                self._sparkline(canvas, cx + cw - 64, cy + 18, 52, 24, hist, color)

        # ---- target ----
        y = 196
        self._section(canvas, x, y, w, "TARGET")
        y += 22
        card_h = 236
        locked = snap.target_label is not None
        rrect(canvas, x, y, x + w, y + card_h, 12, CARD)
        if locked:
            rrect(canvas, x, y, x + w, y + card_h, 12, mix(RED, CARD, 0.4), thickness=1)
        px, py, pw, ph = x + 10, y + 10, w - 20, 150
        rrect(canvas, px, py, px + pw, py + ph, 8, BG)
        if target_pos is not None:
            fh, fw = frame.shape[:2]
            bx1, by1, bx2, by2 = target_pos
            cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
            side_w = max(bx2 - bx1, (by2 - by1) * pw / ph) * 1.2
            side_h = side_w * ph / pw
            M = np.float32([[pw / side_w, 0, pw / 2 - cx * pw / side_w],
                            [0, ph / side_h, ph / 2 - cy * ph / side_h]])
            pip = cv2.warpAffine(frame, M, (pw, ph), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
            canvas[py:py + ph, px:px + pw] = pip
            for (ax, ay), (dx, dy) in (((px + 6, py + 6), (1, 1)), ((px + pw - 7, py + 6), (-1, 1)),
                                       ((px + 6, py + ph - 7), (1, -1)), ((px + pw - 7, py + ph - 7), (-1, -1))):
                sline(canvas, (ax, ay), (ax + dx * 16, ay), RED, 2)
                sline(canvas, (ax, ay), (ax, ay + dy * 16), RED, 2)
            rrect(canvas, px + 10, py + ph - 26, px + 58, py + ph - 10, 6, BG, 0.7)
            scircle(canvas, (px + 19, py + ph - 18), 3, mix(RED, (150, 150, 255), 0.5 + 0.5 * math.sin(now * 4)), -1)
            self.text(px + 27, py + ph - 18, "LIVE", 10, TEXT, True, "lm")
        elif locked:
            self.text(px + pw / 2, py + ph / 2 - 8, "OUT OF VIEW", 15, RED, True, "mm")
            self.text(px + pw / 2, py + ph / 2 + 14, "waiting for the face to come back", 11, MUTED, False, "mm")
        else:
            scircle(canvas, (px + pw / 2, py + ph / 2 - 14), 16, FAINT, 2)
            sline(canvas, (px + pw / 2 - 26, py + ph / 2 - 14), (px + pw / 2 + 26, py + ph / 2 - 14), FAINT, 1)
            sline(canvas, (px + pw / 2, py + ph / 2 - 40), (px + pw / 2, py + ph / 2 + 12), FAINT, 1)
            self.text(px + pw / 2, py + ph / 2 + 30, "Click a person or object to lock", 12, MUTED, False, "mm")

        iy = py + ph + 12
        if locked:
            tgt = next((p for p in snap.people if p.tid == snap.target_tid), None)
            tracking = snap.target_status == "TRACKING"
            sc = GREEN if tracking else RED
            st = "TRACKING" if tracking else "LOST"
            sw = self.tw(st, 10, True) + 18
            self.text(x + 12, iy + 9, self.fit(snap.target_label, 16, True, w - sw - 36), 16, TEXT, True, "lm")
            rrect(canvas, x + w - 12 - sw, iy, x + w - 12, iy + 19, 9, sc)
            self.text(x + w - 12 - sw / 2, iy + 9.5, st, 10, BG, True, "mm")
            cols = [("TRACK", f"T{snap.target_tid}" if tracking else "-"),
                    ("LOCKED", mmss(now - snap.target_since)),
                    ("MATCH", f"{tgt.similarity:.2f}" if tgt and tgt.ident else (
                        f"{tgt.progress}/{tgt.enroll_max}" if tgt else f"{snap.target_lost_frames}f"))]
            colw = (w - 24) / 3
            for i, (k, val) in enumerate(cols):
                cx = x + 12 + i * colw
                self.text(cx, iy + 26, k, 9, MUTED, True)
                self.text(cx, iy + 39, val, 13, TEXT, True)
        else:
            self.text(x + 12, iy + 9, "No target", 15, MUTED, True, "lm")
            self.text(x + 12, iy + 32, "The lock follows who/what it is, even after", 11, FAINT)
            self.text(x + 12, iy + 46, "it leaves the view and comes back.", 11, FAINT)

        # ---- people ----
        y += card_h + 16
        zones_h = 44 + 30 * ((len(zones) + 1) // 2 if zones else 1)
        n_p = sum(1 for p in snap.people if p.kind == "person")
        self._section(canvas, x, y, w, "IN VIEW", f"{n_p} people · {len(snap.people) - n_p} objects")
        y += 22
        row_h = 46
        max_rows = max(1, (H - zones_h - 8 - y) // (row_h + 5))
        if not snap.people:
            rrect(canvas, x, y, x + w, y + row_h, 10, CARD, 0.6)
            self.text(x + w / 2, y + row_h / 2, "Nothing in view", 12, MUTED, False, "mm")
        for p in snap.people[:max_rows]:
            is_t = p.tid == snap.target_tid
            color = self._color(p, snap)
            rrect(canvas, x, y, x + w, y + row_h, 10, CARD_HI if is_t else CARD)
            if is_t:
                rrect(canvas, x, y, x + w, y + row_h, 10, mix(RED, CARD, 0.3), thickness=1)
            rrect(canvas, x, y + 10, x + 4, y + row_h - 10, 2, color)
            ts = 34
            tx, ty = x + 12, y + (row_h - ts) // 2
            th = self._round_thumb(self._thumb_path(p), ts, color, CARD_HI if is_t else CARD)
            if th is not None:
                canvas[ty:ty + ts, tx:tx + ts] = th
            else:
                scircle(canvas, (tx + ts / 2, ty + ts / 2), ts / 2 - 1, LINE, -1)
                self.text(tx + ts / 2, ty + ts / 2, "?", 17, MUTED, True, "mm")
            nx = tx + ts + 10
            self.text(nx, y + 15, self.fit(p.label, 14, True, w - (nx - x) - 62), 14, TEXT, True, "lm")
            known = p.ident is not None
            pre = f"{p.cls} · " if p.kind == "object" else ""
            if known:
                sub = pre + f"in view {mmss(now - p.since)}"
            else:
                sub = pre + (p.hint or f"learning {p.progress}/{p.enroll_max}")
            if p.zones:
                sub += f" · {', '.join(p.zones)}"
            sub_color = RED if p.zones else (AMBER if (not known and p.hint) else MUTED)
            self.text(nx, y + 32, self.fit(sub, 11, False, w - (nx - x) - 62), 11, sub_color, False, "lm")
            # right side: match score or learning ring
            rx = x + w - 30
            if p.ident is not None:
                self.text(rx + 14, y + 16, f"{p.similarity:.2f}", 13, TEXT, True, "rm")
                self.text(rx + 14, y + 31, "match", 9, MUTED, False, "rm")
            else:
                c = (rx + 2, y + row_h / 2)
                sarc(canvas, c, 11, 0, 360, LINE, 3)
                sarc(canvas, c, 11, -90, -90 + 360 * p.progress / p.enroll_max, GREEN, 3)
            y += row_h + 5
        if len(snap.people) > max_rows:
            self.text(x, y, f"+{len(snap.people) - max_rows} more", 11, MUTED)

        # ---- zones ----
        y = H - zones_h
        self._section(canvas, x, y, w, "ZONES", str(len(zones)) if zones else None)
        y += 22
        if not zones:
            self.text(x, y + 10, "Press Z and click corners to draw a zone.", 11, FAINT, False, "lm")
        zw = (w - 8) // 2
        for i, z in enumerate(zones):
            zx, zy = x + (i % 2) * (zw + 8), y + (i // 2) * 30
            occ = z.name in snap.occupied_zones
            col = RED if occ else GREEN
            rrect(canvas, zx, zy, zx + zw, zy + 24, 12, mix(col, PANEL, 0.82))
            scircle(canvas, (zx + 13, zy + 12), 4, col, -1)
            self.text(zx + 23, zy + 12, self.fit(z.name, 12, True, zw - 90), 12, TEXT, True, "lm")
            self.text(zx + zw - 10, zy + 12, "OCCUPIED" if occ else "clear", 10, col, True, "rm")

    # =================================================================================
    # bottom strip
    # =================================================================================
    def _draw_events(self, canvas, snap, now):
        y0 = VIDEO_H
        cv2.line(canvas, (0, y0), (VIDEO_W, y0), LINE, 1)
        x = 16
        self._section(canvas, x, y0 + 12, VIDEO_W - 340, "EVENTS")
        help_x = VIDEO_W - 300
        y = y0 + 34
        if not snap.events:
            self.text(x, y + 9, "No events yet. They appear here as people come and go.", 12, FAINT, False, "lm")
        for t, kind, msg in reversed(snap.events[-6:]):
            age = now - t
            if age < 2.5:   # fresh event: highlight that fades out
                fade = 0.18 * (1 - age / 2.5)
                rrect(canvas, x - 6, y - 2, help_x - 12, y + 20, 6, KIND_COLORS.get(kind, MUTED), fade)
            self.text(x, y + 9, time.strftime("%H:%M:%S", time.localtime(t)), 12, MUTED, False, "lm")
            label = kind.replace("_", " ").upper()
            kw = self.tw(label, 10, True) + 14
            color = KIND_COLORS.get(kind, MUTED)
            rrect(canvas, x + 66, y, x + 66 + kw, y + 18, 9, color, 0.95)
            self.text(x + 66 + kw / 2, y + 9, label, 10, BG, True, "mm")
            self.text(x + 78 + kw, y + 9, self.fit(msg, 12, age < 2.5, help_x - x - 110 - kw), 12,
                      TEXT if age < 2.5 else (205, 199, 195), age < 2.5, "lm")
            y += 22

        rrect(canvas, help_x, y0 + 12, VIDEO_W - 12, H - 12, 12, PANEL)
        keys = [("Click", "lock target"), ("C", "clear target"), ("N", "name target"),
                ("Z", "draw zone"), ("X", "delete zones"), ("T / F", "trails / faces"), ("Q", "quit")]
        ky = y0 + 25
        for k, v in keys:
            kw = self.tw(k, 11, True) + 14
            rrect(canvas, help_x + 12, ky - 9, help_x + 12 + kw, ky + 9, 5, LINE)
            self.text(help_x + 12 + kw / 2, ky, k, 11, TEXT, True, "mm")
            self.text(help_x + 22 + kw, ky, v, 12, MUTED, False, "lm")
            ky += 19
