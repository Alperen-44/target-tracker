from conftest import Identity

from target_tracker.object_db import ObjectDB


def obj(seed):
    # object fingerprints are much tighter than faces (same object >= 0.71)
    return Identity(seed, dim=320, spread=0.35)


def test_objects_only_match_their_own_class(db_path):
    mug = obj(1)
    db = ObjectDB(db_path)
    oid = db.enroll("cup", [mug.sample() for _ in range(4)])
    assert db.rank(mug.sample(), "cup")[0] == oid
    assert db.rank(mug.sample(), "cell phone")[0] is None   # never compared across classes


def test_two_objects_get_two_ids_and_persist(db_path):
    a, b = obj(1), obj(2)
    db = ObjectDB(db_path)
    oa = db.enroll("cup", [a.sample() for _ in range(4)])
    ob = db.enroll("cup", [b.sample() for _ in range(4)])
    again = ObjectDB(db_path)
    assert again.rank(a.sample(), "cup")[0] == oa
    assert again.rank(b.sample(), "cup")[0] == ob
    assert again.label(oa) == "cup O1"


def test_rename_merge_and_duplicates(db_path):
    a = obj(5)
    db = ObjectDB(db_path)
    o1 = db.enroll("bottle", [a.sample() for _ in range(4)])
    o2 = db.enroll("bottle", [a.sample() for _ in range(4)])
    assert (o1, o2) in [(x, y) for x, y, _ in db.duplicates()]
    db.rename(o1, "Water")
    assert db.label(o1) == "Water (O1)"
    db.merge(o1, o2)
    assert list(db.info) == [o1]
