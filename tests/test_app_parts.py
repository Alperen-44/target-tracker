"""Config, video source, screen rendering, full AI pipeline (with fakes) and the dashboard API."""
import time

import cv2
import numpy as np
import pytest
from conftest import FakeFaceEngine, FakeObjectEngine, Identity

from target_tracker.camera import CameraStream
from target_tracker.config import load_config
from target_tracker.hud import HUD, H, MotionBox, W
from target_tracker.pipeline import Person, Pipeline, Snapshot
from target_tracker.zones import Zone, ZoneEditor


def wait_for(cond, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


# ---------- config ----------
def test_config_file_and_overrides(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("source: demo.mp4\nconf: 0.3\n")
    cfg = load_config(f, conf=0.5, model=None)
    assert cfg.source == "demo.mp4" and cfg.conf == 0.5 and cfg.model == "yolov8n.pt"
    f.write_text("sorce: typo\n")
    with pytest.raises(ValueError):
        load_config(f)


# ---------- video source ----------
def test_video_file_source_plays_and_ends(tmp_path):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 50, (160, 120))
    for i in range(10):
        out.write(np.full((120, 160, 3), i * 20, np.uint8))
    out.release()
    cam = CameraStream(path)
    assert not cam.live and not cam.mirror
    assert wait_for(lambda: cam.ended, 5)
    assert cam.read()[0] == 10
    cam.stop()


# ---------- screen ----------
def test_motion_box_moves_in_even_steps_between_ai_updates():
    t0 = 1000.0
    mb = MotionBox((0, 0, 100, 100), t0, t0)
    xs = []
    for i in range(1, 61):                       # 30 fps screen, AI result every 2nd frame
        now = t0 + i / 30
        if i % 2 == 0:
            x = 300 * (now - t0)                 # object moves 300 px/s
            mb.observe((x, 0, x + 100, 100), now)
        mb.step(now, 1 / 30)
        xs.append(mb.pos[0])
    steps = np.diff(xs[20:])
    assert np.std(steps) < 0.5 and abs(np.mean(steps) - 10) < 0.5


def test_hud_renders_and_maps_clicks(tmp_path, frame):
    hud = HUD(tmp_path / "faces", tmp_path / "objects")
    now = time.time()
    snap = Snapshot(frame_id=1, ts=now, people=[
        Person(1, (100, 100, 400, 700), 1, "#1 Alperen Artuç", 0, now - 5, [], 0.8),
        Person(2, (600, 300, 760, 480), None, "Unknown cup T2", 1, now, ["Door"], kind="object", cls="cup"),
    ], target_tid=1, target_ident=("P", 1), target_label="#1 Alperen Artuç", target_status="TRACKING")
    zones = [Zone("Door", [(500, 200), (900, 200), (900, 600), (500, 600)])]
    img = None
    for _ in range(3):
        img = hud.render(frame, snap, zones, ZoneEditor(), 30.0)
    assert img.shape == (H, W, 3)
    assert hud.to_frame(512, 288) == (640, 360)          # centre of the video area
    assert hud.to_frame(W - 10, 10) is None              # sidebar is not video


# ---------- full pipeline with fakes ----------
class FakeCam:
    def __init__(self, frame):
        self.frame, self.i = frame, 0

    def read(self):
        self.i += 1
        time.sleep(0.005)
        return self.i, self.frame


class FakeModel:
    names = {0: "person", 41: "cup"}

    class _Boxes:
        xyxy = [np.array([100, 100, 500, 700]), np.array([600, 300, 760, 480])]
        id = [3, 8]
        cls = [0, 41]

    class _Result:
        pass

    def track(self, *a, **k):
        r = self._Result()
        r.boxes = self._Boxes()
        return [r]


def make_pipeline(db_path, frame, tmp_path):
    fe, oe = FakeFaceEngine(), FakeObjectEngine()
    fe.show(Identity(1), (220, 150, 340, 290))
    oe.show(Identity(5, dim=320, spread=0.35), (600, 300, 760, 480))
    return Pipeline(FakeCam(frame), FakeModel(), "cpu", "unused.yaml", 0.1, db_path, [], sound=False,
                    objects_dir=tmp_path / "objects", face_engine=fe, object_engine=oe)


def test_pipeline_identifies_and_remembers_after_restart(db_path, frame, tmp_path):
    for run in range(2):
        p = make_pipeline(db_path, frame, tmp_path)
        p.start()
        ok = wait_for(lambda p=p: len(p.snapshot.people) == 2 and all(x.ident for x in p.snapshot.people))
        p.stop()
        assert ok, p.error
        idents = sorted(x.ident for x in p.snapshot.people)
        assert idents == [("O", 1), ("P", 1)], f"run {run}: {idents}"


def test_pipeline_click_locks_object(db_path, frame, tmp_path):
    p = make_pipeline(db_path, frame, tmp_path)
    p.start()
    assert wait_for(lambda: any(x.oid for x in p.snapshot.people))
    p.click(680, 390)
    assert wait_for(lambda: p.snapshot.target_ident == ("O", 1))
    p.stop()


# ---------- dashboard ----------
def test_dashboard_api(db_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import importlib

    from fastapi.testclient import TestClient

    monkeypatch.setenv("FACES_DB", db_path)
    from target_tracker import dashboard
    importlib.reload(dashboard)
    from target_tracker.face_db import FaceDB
    db = FaceDB(db_path)
    pid = db.enroll([Identity(1).sample()])

    c = TestClient(dashboard.app)
    assert c.get("/").status_code == 200
    assert c.get("/api/persons").json()[0]["id"] == pid
    assert c.patch(f"/api/persons/{pid}", json={"name": "Alperen"}).status_code == 200
    assert c.get("/api/persons").json()[0]["name"] == "Alperen"
    assert c.patch(f"/api/persons/{pid}", json={"name": ""}).status_code == 400
    assert c.get("/api/objects").json() == []
    assert c.get("/api/stats").json()["persons"] == 1
    assert c.delete(f"/api/persons/{pid}").status_code == 200
    assert c.get("/api/persons").json() == []
