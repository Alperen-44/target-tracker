"""Web dashboard for the people & object database (FastAPI).

    uvicorn dashboard:app --port 8000      ->  http://localhost:8000

Runs next to step5_app.py; changes made here (rename / merge / delete) are picked
up by the running app automatically.
"""
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from face_db import FaceDB
from object_db import ObjectDB

BASE = Path(__file__).parent
DB_PATH = os.environ.get("FACES_DB", str(BASE / "faces.db"))
DIRS = {"persons": BASE / "faces", "objects": BASE / "objects"}

app = FastAPI(title="Target Tracker Dashboard")


def get_db(kind: str):
    # one connection per request: simple and safe with FastAPI's thread pool
    if kind == "persons":
        return FaceDB(DB_PATH, check_same_thread=False)
    if kind == "objects":
        return ObjectDB(DB_PATH, check_same_thread=False)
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


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Target Tracker</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root{--bg:#0f1115;--card:#181b22;--line:#2a2f3a;--text:#e6e8ee;--muted:#8b93a7;--acc:#4f8cff;--red:#ff5c5c;--green:#3ecf8e;--amber:#ffbe28}
 *{box-sizing:border-box} body{margin:0;font:14px/1.45 system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text)}
 header{padding:18px 24px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:24px;flex-wrap:wrap}
 h1{font-size:18px;margin:0;margin-right:auto} .stat{color:var(--muted)} .stat b{color:var(--text);font-size:18px;margin-right:4px}
 main{display:grid;grid-template-columns:1fr 420px;gap:24px;padding:24px} @media(max-width:1000px){main{grid-template-columns:1fr}}
 h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 12px}
 section+section{margin-top:28px}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:14px}
 .card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
 .card img,.ph{width:100%;aspect-ratio:1;object-fit:cover;display:block;background:#222}
 .ph{display:grid;place-items:center;color:var(--muted);font-size:42px}
 .body{padding:10px;display:grid;gap:8px} .pid{font-weight:600} .meta{color:var(--muted);font-size:12px}
 .cls{display:inline-block;font-size:11px;padding:1px 6px;border-radius:4px;background:#232836;color:var(--muted);margin-left:4px}
 input,select,button{font:inherit;border-radius:6px;border:1px solid var(--line);background:#11141a;color:var(--text);padding:6px 8px}
 button{cursor:pointer;background:#232836} button:hover{border-color:var(--acc)} .danger:hover{border-color:var(--red);color:var(--red)}
 .row{display:flex;gap:6px} .row input,.row select{flex:1;min-width:0}
 .sugg{display:flex;align-items:center;gap:10px;background:#2a2412;border:1px solid #5a4a1a;border-radius:10px;padding:8px 10px;margin-bottom:8px}
 .sugg img{width:40px;height:40px;border-radius:50%;object-fit:cover;background:#222} .sugg span{flex:1}
 table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
 td{padding:7px 10px;border-bottom:1px solid var(--line);font-size:13px} td.t{color:var(--muted);white-space:nowrap}
 .k{font-size:11px;padding:2px 6px;border-radius:4px;background:#232836} .zone_enter{background:#4a1c1c;color:var(--red)}
 .enter{background:#173a2b;color:var(--green)} .empty{color:var(--muted);padding:20px}
</style></head><body>
<header><h1>Target Tracker</h1>
 <span class="stat"><b id="s-persons">-</b>people</span>
 <span class="stat"><b id="s-objects">-</b>objects</span>
 <span class="stat"><b id="s-present">-</b>present now</span>
 <span class="stat"><b id="s-events">-</b>events today</span>
 <span class="stat"><b id="s-alerts">-</b>zone alerts today</span></header>
<main>
 <div>
  <section id="sugg-wrap" style="display:none"><h2>Possible duplicates</h2><div id="sugg"></div></section>
  <section><h2>People</h2><div class="grid" id="persons"></div></section>
  <section><h2>Objects</h2><div class="grid" id="objects"></div></section>
 </div>
 <section><h2>Recent events</h2><table id="events"></table></section>
</main>
<script>
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt = t => new Date(t*1000).toLocaleString();
const label = (kind, e) => kind === "persons" ? "#" + e.id + (e.name ? " " + e.name : "")
                                             : (e.name ? e.name + " (O" + e.id + ")" : e.cls + " O" + e.id);
const data = {persons: [], objects: []};

async function api(method, url, body) {
  const r = await fetch(url, {method, headers: {"Content-Type": "application/json"},
                              body: body ? JSON.stringify(body) : undefined});
  if (!r.ok) { alert((await r.json()).detail || r.statusText); return false; }
  return true;
}

function render(kind) {
  const list = data[kind], box = $("#" + kind);
  if (!list.length) { box.innerHTML = `<div class="empty">Nothing yet. Run step5_app.py and show ${kind === "persons" ? "a face" : "an object"} to the camera.</div>`; return; }
  box.innerHTML = list.map(e => `
    <div class="card">
      ${e.photo_v ? `<img src="/photo/${kind}/${e.id}.jpg?v=${e.photo_v}" alt="">` : `<div class="ph">?</div>`}
      <div class="body">
        <div class="pid">${esc(label(kind, e))}${kind === "objects" ? `<span class="cls">${esc(e.cls)}</span>` : ""}</div>
        <div class="meta">seen ${e.seen_count}x · ${e.vectors} samples<br>last: ${fmt(e.last_seen)}</div>
        <div class="row"><input id="n-${kind}-${e.id}" placeholder="Name" value="${esc(e.name)}">
          <button onclick="rename('${kind}',${e.id})">Save</button></div>
        <div class="row"><select id="m-${kind}-${e.id}"><option value="">Same as…</option>
          ${list.filter(o => o.id !== e.id && o.cls === e.cls).map(o => `<option value="${o.id}">${esc(label(kind, o))}</option>`).join("")}
          </select><button onclick="merge('${kind}',${e.id})">Merge</button></div>
        <button class="danger" onclick="del('${kind}',${e.id})">Delete</button>
      </div></div>`).join("");
}

async function rename(kind, id) { if (await api("PATCH", `/api/${kind}/${id}`, {name: $(`#n-${kind}-${id}`).value})) load(true); }
async function del(kind, id) { if (confirm(`Delete this entry and all its data?`) && await api("DELETE", `/api/${kind}/${id}`)) load(true); }
async function merge(kind, id, keepId) {
  const keep = keepId ?? $(`#m-${kind}-${id}`).value; if (!keep) return;
  if (confirm(`Merge into the other entry? This cannot be undone.`) && await api("POST", `/api/${kind}/${keep}/merge/${id}`)) load(true);
}

async function load(force) {
  const [p, o, e, s, g] = await Promise.all(["/api/persons", "/api/objects", "/api/events?limit=40", "/api/stats", "/api/suggestions"]
                                            .map(u => fetch(u).then(r => r.json())));
  $("#s-persons").textContent = s.persons; $("#s-objects").textContent = s.objects;
  $("#s-present").textContent = s.present; $("#s-events").textContent = s.events_today;
  $("#s-alerts").textContent = s.zone_alerts_today;
  const editing = document.activeElement && ["INPUT","SELECT"].includes(document.activeElement.tagName);
  if (force || !editing) { data.persons = p; data.objects = o; render("persons"); render("objects"); }
  $("#sugg-wrap").style.display = g.length ? "" : "none";
  $("#sugg").innerHTML = g.map(x => `<div class="sugg">
      <img src="/photo/${x.kind}/${x.a}.jpg" onerror="this.style.visibility='hidden'">
      <img src="/photo/${x.kind}/${x.b}.jpg" onerror="this.style.visibility='hidden'">
      <span><b>${esc(x.b_label)}</b> may be the same as <b>${esc(x.a_label)}</b> (score ${x.score})</span>
      <button onclick="merge('${x.kind}',${x.b},${x.a})">Merge</button></div>`).join("");
  $("#events").innerHTML = e.length ? e.map(ev => `<tr><td class="t">${fmt(ev.at)}</td>
      <td><span class="k ${ev.kind}">${ev.kind.replace("_"," ")}</span></td>
      <td>${esc(ev.subject || (ev.person_id != null ? "#" + ev.person_id + (ev.name ? " " + ev.name : "") : "unknown T" + (ev.track_id ?? "?")))}</td>
      <td>${esc(ev.zone || "")}</td></tr>`).join("")
    : '<tr><td class="empty">No events yet.</td></tr>';
}
load(true); setInterval(load, 3000);
</script></body></html>"""
