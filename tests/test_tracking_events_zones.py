from target_tracker.events import EXIT_AFTER, EventTracker
from target_tracker.face_db import FaceDB
from target_tracker.tracking import StableIDMapper, TargetLock
from target_tracker.zones import Zone, ZoneEditor, load_zones, save_zones


# ---------- stable IDs ----------
def test_mapper_hides_a_tracker_id_switch():
    m = StableIDMapper()
    b, _, _ = m.update({1: (100, 100, 200, 300)}, {1: "person"})
    sid = next(iter(b))
    m.update({}, {})                                   # brief dropout
    b, _, raw = m.update({5: (110, 100, 210, 300)}, {5: "person"})   # tracker opens a new ID nearby
    assert list(b) == [sid] and raw[sid] == 5


def test_mapper_does_not_merge_far_away_or_other_class():
    m = StableIDMapper()
    m.update({1: (100, 100, 200, 300)}, {1: "person"})
    m.update({}, {})
    b, _, _ = m.update({2: (900, 100, 1000, 300), 3: (100, 100, 200, 300)}, {2: "person", 3: "cup"})
    assert 1 not in b


# ---------- target lock ----------
def test_click_locks_smallest_box_and_handoff_on_id_switch():
    lock = TargetLock()
    boxes = {1: (0, 0, 600, 600), 2: (100, 100, 200, 200)}
    lock.update(boxes)
    lock.pending_click = (150, 150)
    lock.resolve_click(boxes)
    assert lock.target_id == 2                         # phone inside the person box
    assert "TRACKING" in lock.update(boxes)
    assert "LOST" in lock.update({1: boxes[1]})
    lock.update({1: boxes[1], 9: (105, 100, 205, 200)})
    assert lock.target_id == 9                         # new ID at the same spot takes over


# ---------- events ----------
def test_enter_exit_and_single_zone_alert(db_path):
    db = FaceDB(db_path)
    ev = EventTracker(db)
    zone = [Zone("Door", [(0, 0), (100, 0), (100, 100), (0, 100)])]
    ident = {1: ("P", 1)}

    def label(t):
        return "#1"

    assert ev.update(1, {1: (300, 300, 400, 400)}, ident.get, label, zone) == []
    assert ev.update(2, {1: (20, 20, 60, 60)}, ident.get, label, zone) == ["#1 entered Door"]
    assert ev.update(3, {1: (20, 20, 60, 60)}, ident.get, label, zone) == []      # no repeat
    ev.update(4 + EXIT_AFTER, {}, ident.get, label, zone)
    kinds = [k for _, k, _ in ev.log]
    assert kinds == ["enter", "zone_enter", "zone_exit", "exit"]


def test_unknown_that_gets_recognized_does_not_alert_twice(db_path):
    ev = EventTracker(FaceDB(db_path))
    zone = [Zone("Door", [(0, 0), (100, 0), (100, 100), (0, 100)])]
    known = {}
    alerts = []
    for f in range(1, 10):
        if f == 5:
            known[1] = ("P", 1)
        alerts += ev.update(f, {1: (20, 20, 60, 60)}, known.get, lambda t: "x", zone)
    assert len(alerts) == 1


# ---------- zones ----------
def test_zone_contains_and_roundtrip(tmp_path):
    z = Zone("Desk", [(0, 0), (10, 0), (10, 10), (0, 10)])
    assert z.contains((5, 5)) and not z.contains((20, 5))
    p = tmp_path / "zones.json"
    save_zones(p, [z])
    assert load_zones(p) == [z]


def test_zone_editor_needs_three_corners():
    e = ZoneEditor()
    e.start()
    e.add(0, 0)
    e.add(5, 5)
    assert e.finish([]) is None
    e.start()
    for p in [(0, 0), (10, 0), (10, 10)]:
        e.add(*p)
    assert e.finish([]).name == "Zone 1"
