"""Manage the people & object database from the terminal.

  python -m target_tracker.manage list
  python -m target_tracker.manage rename 3 Alperen
  python -m target_tracker.manage rename O2 "My phone"
  python -m target_tracker.manage merge 1 4          # #4 is the same person as #1 -> keep #1
  python -m target_tracker.manage delete 4
  python -m target_tracker.manage duplicates         # pairs that look like the same entry
  python -m target_tracker.manage events [--limit 20]
"""
import argparse
from datetime import datetime

from .face_db import FaceDB
from .object_db import ObjectDB
from .paths import DB_PATH, FACES_DIR, OBJECTS_DIR, migrate_legacy_layout


def ts(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")


def parse_ref(ref: str) -> tuple[str, int]:
    """'3' -> person 3, 'O2' -> object 2."""
    ref = ref.strip()
    if ref[:1].upper() == "O":
        return "objects", int(ref[1:])
    return "persons", int(ref.lstrip("#"))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="target-tracker-db", description="People & object database manager")
    p.add_argument("--db", default=str(DB_PATH))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("rename"); r.add_argument("ref"); r.add_argument("name")
    m = sub.add_parser("merge"); m.add_argument("keep"); m.add_argument("drop")
    d = sub.add_parser("delete"); d.add_argument("ref")
    sub.add_parser("duplicates")
    e = sub.add_parser("events"); e.add_argument("--limit", type=int, default=20)
    args = p.parse_args(argv)

    migrate_legacy_layout()
    dbs = {"persons": FaceDB(args.db), "objects": ObjectDB(args.db)}
    dirs = {"persons": FACES_DIR, "objects": OBJECTS_DIR}

    if args.cmd == "list":
        people = dbs["persons"].list_persons()
        print(f"PEOPLE ({len(people)})")
        for pid, name, seen, created, last, n in people:
            print(f"  #{pid:<4} {name or '-':<18} seen {seen:>4}x  samples {n:>2}  "
                  f"first {ts(created)}  last {ts(last)}")
        objs = dbs["objects"].list_objects()
        print(f"OBJECTS ({len(objs)})")
        for oid, cls, name, seen, _created, last, n in objs:
            print(f"  O{oid:<4} {name or '-':<18} {cls:<12} seen {seen:>4}x  samples {n:>2}  last {ts(last)}")
    elif args.cmd == "rename":
        kind, i = parse_ref(args.ref)
        print("Renamed." if dbs[kind].rename(i, args.name) else "Not found.")
    elif args.cmd == "merge":
        (k1, keep), (k2, drop) = parse_ref(args.keep), parse_ref(args.drop)
        if k1 != k2:
            raise SystemExit("Cannot merge a person with an object.")
        dbs[k1].merge(keep, drop)
        (dirs[k1] / f"{drop}.jpg").unlink(missing_ok=True)
        print(f"{args.drop} merged into {args.keep}.")
    elif args.cmd == "delete":
        kind, i = parse_ref(args.ref)
        if input(f"Delete {args.ref} and all its data? [y/N] ").lower() == "y":
            ok = dbs[kind].delete(i)
            (dirs[kind] / f"{i}.jpg").unlink(missing_ok=True)
            print("Deleted." if ok else "Not found.")
    elif args.cmd == "duplicates":
        found = False
        for db in dbs.values():
            for a, b, score in db.duplicates():
                found = True
                print(f"{db.label(b):<28} looks like {db.label(a):<28} score {score:.2f}")
        if not found:
            print("No likely duplicates.")
    elif args.cmd == "events":
        for _, pid, name, tid, kind, zone, at, subject in dbs["persons"].recent_events(args.limit):
            who = subject or (f"#{pid} {name or ''}" if pid else f"T{tid}")
            print(f"{ts(at)}  {kind:<10} {who}" + (f"  [{zone}]" if zone else ""))


if __name__ == "__main__":
    main()
