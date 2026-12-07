"""Manage the face database from the terminal.

  python manage_faces.py list
  python manage_faces.py rename 3 Alperen
  python manage_faces.py merge 1 4        # #4 was the same person as #1 -> keep #1
  python manage_faces.py delete 4
  python manage_faces.py sightings [3]    # recognition log (last 20)
"""
import argparse
from datetime import datetime

from face_db import FaceDB


def ts(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def main() -> None:
    p = argparse.ArgumentParser(description="Face database manager")
    p.add_argument("--db", default="faces.db")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("rename"); r.add_argument("id", type=int); r.add_argument("name")
    m = sub.add_parser("merge"); m.add_argument("keep", type=int); m.add_argument("drop", type=int)
    d = sub.add_parser("delete"); d.add_argument("id", type=int)
    s = sub.add_parser("sightings"); s.add_argument("id", type=int, nargs="?")
    args = p.parse_args()

    db = FaceDB(args.db)

    if args.cmd == "list":
        rows = db.list_persons()
        if not rows:
            print("Database is empty.")
        for pid, name, seen, created, last, n_emb in rows:
            print(f"#{pid:<3} {name or '-':<15} seen {seen:>3}x  vectors {n_emb:>2}  "
                  f"first {ts(created)}  last {ts(last)}")
    elif args.cmd == "rename":
        print("Renamed." if db.rename(args.id, args.name) else "No such person.")
    elif args.cmd == "merge":
        db.merge(args.keep, args.drop)
        print(f"#{args.drop} merged into #{args.keep}.")
    elif args.cmd == "delete":
        if input(f"Delete #{args.id} and all its face data? [y/N] ").lower() == "y":
            print("Deleted." if db.delete(args.id) else "No such person.")
    elif args.cmd == "sightings":
        q = "SELECT person_id, seen_at FROM sightings"
        params: tuple = ()
        if args.id is not None:
            q += " WHERE person_id = ?"
            params = (args.id,)
        for pid, t in db.conn.execute(q + " ORDER BY seen_at DESC LIMIT 20", params):
            print(f"{ts(t)}  {db.label(pid)}")


if __name__ == "__main__":
    main()
