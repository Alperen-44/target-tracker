import sqlite3

import numpy as np
from conftest import Identity, unit

from target_tracker.face_db import FaceDB


def test_enroll_match_and_persistence(db_path):
    alice, bob = Identity(1), Identity(2)
    db = FaceDB(db_path)
    a = db.enroll([alice.sample() for _ in range(5)])
    b = db.enroll([bob.sample() for _ in range(5)])
    assert db.match(alice.sample())[0] == a
    assert db.match(bob.sample())[0] == b

    reopened = FaceDB(db_path)                 # survives a restart
    assert reopened.match(alice.sample())[0] == a


def test_stranger_is_not_matched(db_path):
    db = FaceDB(db_path)
    db.enroll([Identity(1).sample() for _ in range(5)])
    pid, score = db.match(Identity(99).sample())
    assert pid is None and score < 0.3


def test_ambiguous_query_is_not_matched(db_path):
    a, b = Identity(1), Identity(2)
    db = FaceDB(db_path)
    db.enroll([a.sample() for _ in range(5)])
    db.enroll([b.sample() for _ in range(5)])
    halfway = unit(a.base + b.base)             # looks equally like both -> margin too small
    assert db.match(halfway)[0] is None


def test_learn_rejects_samples_of_someone_else(db_path):
    a, b = Identity(1), Identity(2)
    db = FaceDB(db_path)
    pa = db.enroll([a.sample() for _ in range(3)])
    db.enroll([b.sample() for _ in range(3)])
    before = int((db.owner == pa).sum())
    assert not db.learn(pa, b.sample())          # wrong person: gallery stays clean
    assert int((db.owner == pa).sum()) == before


def test_rename_merge_delete(db_path):
    a = Identity(1)
    db = FaceDB(db_path)
    p1 = db.enroll([a.sample() for _ in range(3)])
    p2 = db.enroll([a.sample() for _ in range(3)])   # same person enrolled twice
    assert db.rename(p1, "Alperen") and db.label(p1) == "#1 Alperen"
    db.log_sighting(p2)
    db.merge(p1, p2)
    assert set(db.names) == {p1}
    assert db.delete(p1) and db.names == {}


def test_changes_from_another_process_are_picked_up(db_path):
    app = FaceDB(db_path)
    dashboard = FaceDB(db_path)
    pid = dashboard.enroll([Identity(1).sample()])
    dashboard.rename(pid, "Bob")
    assert app.refresh_if_changed()
    assert app.names[pid] == "Bob"
    assert not app.refresh_if_changed()


def test_events_and_old_schema_migration(db_path):
    # a database created by an older version (events table without 'subject')
    c = sqlite3.connect(db_path)
    c.executescript("""CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, person_id INTEGER,
                       track_id INTEGER, kind TEXT NOT NULL, zone TEXT, at REAL NOT NULL);""")
    c.commit()
    c.close()
    db = FaceDB(db_path)
    db.log_event("zone_enter", None, 3, "Door", subject="cup O1")
    ev = db.recent_events(5)[0]
    assert ev[4] == "zone_enter" and ev[5] == "Door" and ev[7] == "cup O1"


def test_vectors_are_float32_unit(db_path):
    db = FaceDB(db_path)
    db.enroll([Identity(3).sample()])
    assert db.matrix.dtype == np.float32
    assert np.allclose(np.linalg.norm(db.matrix, axis=1), 1, atol=1e-5)
