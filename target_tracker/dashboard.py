"""Web dashboard for the people & object database (FastAPI).

    uvicorn target_tracker.dashboard:app --port 8000      ->  http://localhost:8000

Runs next to the app (python -m target_tracker); changes made here (rename / merge / delete) are picked
up by the running app automatically.
"""
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .face_db import FaceDB
from .object_db import ObjectDB
from .paths import DB_PATH, FACES_DIR, OBJECTS_DIR, migrate_legacy_layout

migrate_legacy_layout()
DB = os.environ.get("FACES_DB", str(DB_PATH))
DIRS = {"persons": FACES_DIR, "objects": OBJECTS_DIR}

app = FastAPI(title="Target Tracker Dashboard")


def get_db(kind: str):
    # one connection per request: simple and safe with FastAPI's thread pool
    if kind == "persons":
        return FaceDB(DB, check_same_thread=False)
    if kind == "objects":
        return ObjectDB(DB, check_same_thread=False)
    raise HTTPException(404, "Unknown kind")


def photo_v(kind: str, i: int) -> int:
    p = DIRS[kind] / f"{i}.jpg"
    return int(p.stat().st_mtime) if p.exists() else 0


class RenameBody(BaseModel):
    name: str


@app.get("/api/persons")
def persons():
    return [{"id": pid, "name": name, "cls": "person", "seen_count": seen, "created_at": created,
             "last_seen": last, "vectors": n, "photo_v": photo_v("persons", pid)}
            for pid, name, seen, created, last, n in get_db("persons").list_persons()]


@app.get("/api/objects")
def objects():
    return [{"id": oid, "name": name, "cls": cls, "seen_count": seen, "created_at": created,
             "last_seen": last, "vectors": n, "photo_v": photo_v("objects", oid)}
            for oid, cls, name, seen, created, last, n in get_db("objects").list_objects()]


def _exists(db, kind, i) -> bool:
    return i in (db.names if kind == "persons" else db.info)


@app.patch("/api/{kind}/{i}")
def rename(kind: str, i: int, body: RenameBody):
    name = body.name.strip()
    if not name or len(name) > 40:
        raise HTTPException(400, "Name must be 1-40 characters")
    if not get_db(kind).rename(i, name):
        raise HTTPException(404, "Not found")
    return {"ok": True}


@app.delete("/api/{kind}/{i}")
def delete(kind: str, i: int):
    if not get_db(kind).delete(i):
        raise HTTPException(404, "Not found")
    (DIRS[kind] / f"{i}.jpg").unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/{kind}/{keep}/merge/{drop}")
def merge(kind: str, keep: int, drop: int):
    db = get_db(kind)
    if keep == drop or not _exists(db, kind, keep) or not _exists(db, kind, drop):
        raise HTTPException(400, "Pick two different existing entries")
    if kind == "objects" and db.info[keep][0] != db.info[drop][0]:
        raise HTTPException(400, "Only objects of the same type can be merged")
    db.merge(keep, drop)
    (DIRS[kind] / f"{drop}.jpg").unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/suggestions")
def suggestions():
    """Pairs that look like the same person/object saved twice."""
    out = []
    for kind in ("persons", "objects"):
        db = get_db(kind)
        for a, b, score in db.duplicates()[:10]:
            out.append({"kind": kind, "a": a, "b": b, "score": round(score, 3),
                        "a_label": db.label(a), "b_label": db.label(b)})
    return out


@app.get("/api/events")
def events(limit: int = 50):
    return [{"id": eid, "person_id": pid, "name": name, "track_id": tid, "kind": kind,
             "zone": zone, "at": at, "subject": subject}
            for eid, pid, name, tid, kind, zone, at, subject in get_db("persons").recent_events(min(limit, 500))]


@app.get("/api/stats")
def stats():
    db = get_db("persons")
    midnight = time.mktime(time.localtime()[:3] + (0, 0, 0, 0, 0, -1))
    c = db.conn
    present = c.execute("""
        SELECT COUNT(*) FROM (
            SELECT person_id, kind FROM events e
            WHERE kind IN ('enter','exit') AND person_id IS NOT NULL
              AND at = (SELECT MAX(at) FROM events WHERE person_id = e.person_id
                        AND kind IN ('enter','exit'))
        ) WHERE kind = 'enter'""").fetchone()[0]
    return {
        "persons": len(db.names),
        "objects": len(get_db("objects").info),
        "present": present,
        "events_today": c.execute("SELECT COUNT(*) FROM events WHERE at >= ?", (midnight,)).fetchone()[0],
        "zone_alerts_today": c.execute(
            "SELECT COUNT(*) FROM events WHERE kind='zone_enter' AND at >= ?", (midnight,)).fetchone()[0],
    }


@app.get("/photo/{kind}/{i}.jpg")
def photo(kind: str, i: int):
    if kind not in DIRS:
        raise HTTPException(404)
    path = DIRS[kind] / f"{i}.jpg"
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


PAGE = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE
