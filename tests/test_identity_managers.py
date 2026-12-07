"""Decision logic of face & object identification, with fake engines (no models)."""
from conftest import FakeFaceEngine, FakeObjectEngine, Identity

from target_tracker import face_identity as fi
from target_tracker import object_identity as oi
from target_tracker.face_db import FaceDB
from target_tracker.object_db import ObjectDB

PERSON_BOX = (100, 100, 500, 700)
FACE_BOX = (220, 150, 340, 290)       # 120 px wide face inside the person


def run_frames(ids, engine, boxes, start, n, step=2):
    for k in range(n):
        ids.update(None, start + k * step, boxes)
    return start + n * step


def test_new_face_is_enrolled_then_recognized_on_a_new_track(db_path):
    db, eng = FaceDB(db_path), FakeFaceEngine()
    ids = fi.IdentityManager(db, eng)
    alice = Identity(1)
    eng.show(alice, FACE_BOX)

    f = run_frames(ids, eng, {1: PERSON_BOX}, 0, fi.ENROLL_AFTER + 1)
    assert ids.person_of(1) == 1 and len(db.names) == 1

    # she leaves and comes back with a different track id -> same person, no new enrollment
    f = run_frames(ids, eng, {7: PERSON_BOX}, f + 400, fi.DECIDE_AFTER + 1)
    assert ids.person_of(7) == 1 and len(db.names) == 1


def test_two_people_get_two_ids(db_path):
    db, eng = FaceDB(db_path), FakeFaceEngine()
    ids = fi.IdentityManager(db, eng)
    eng.show(Identity(1), FACE_BOX)
    run_frames(ids, eng, {1: PERSON_BOX}, 0, fi.ENROLL_AFTER + 1)
    eng.clear()
    eng.show(Identity(2), FACE_BOX)
    run_frames(ids, eng, {2: PERSON_BOX}, 1000, fi.ENROLL_AFTER + 1)
    assert ids.person_of(1) != ids.person_of(2)
    assert len(db.names) == 2


def test_small_face_asks_to_come_closer_and_learns_nothing(db_path):
    db, eng = FaceDB(db_path), FakeFaceEngine()
    ids = fi.IdentityManager(db, eng)
    eng.show(Identity(1), (250, 150, 280, 180))      # 30 px face
    run_frames(ids, eng, {1: PERSON_BOX}, 0, 10)
    assert ids.hint_of(1) == "come closer"
    assert ids.progress(1) == 0 and len(db.names) == 0


def test_identity_is_not_switched_by_a_single_bad_check(db_path):
    db, eng = FaceDB(db_path), FakeFaceEngine()
    ids = fi.IdentityManager(db, eng)
    a, b = Identity(1), Identity(2)
    eng.show(a, FACE_BOX)
    f = run_frames(ids, eng, {1: PERSON_BOX}, 0, fi.ENROLL_AFTER + 1)
    eng.clear()
    eng.show(b, FACE_BOX)
    f = run_frames(ids, eng, {2: PERSON_BOX}, f + 400, fi.ENROLL_AFTER + 1)
    pid_a = ids.person_of(1)
    # one contradicting check on track 1 must not flip it
    eng.clear()
    eng.show(b, FACE_BOX)
    ids.update(None, f + 1000, {1: PERSON_BOX})
    assert ids.person_of(1) == pid_a


def test_object_is_remembered_and_recognized_again(db_path, frame):
    db, eng = ObjectDB(db_path), FakeObjectEngine()
    ids = oi.ObjectIdentityManager(db, eng, __import__("pathlib").Path(db_path).parent / "objects")
    mug = Identity(3, dim=320, spread=0.35)
    box = (600, 300, 760, 480)
    eng.show(mug, box)
    for k in range(40):
        ids.update(frame, k, {5: box}, {5: "cup"})
    assert ids.object_of(5) == 1
    for k in range(40):
        ids.update(frame, 1000 + k, {9: box}, {9: "cup"})
    assert ids.object_of(9) == 1 and len(db.info) == 1
