"""Persistent face database (SQLite).

persons     : one row per known person (stable person ID, optional name, stats)
embeddings  : several face vectors per person (different angles/lighting)
sightings   : log of every time a person was recognized
events      : enter/exit of the camera view and of zones (step 5)

Safe to use from two processes at once (recognizer + web dashboard):
WAL mode + busy timeout, and refresh_if_changed() reloads after outside edits.

All embeddings are also kept in memory as one matrix for fast matching.
"""
import sqlite3
import time

import numpy as np

from .gallery import best_two, duplicate_pairs, rank

# Scores are "mean of the top-3 similarities" per person (see gallery.py).
# Calibrated on real data: genuine >= 0.41, impostors <= 0.38.
MATCH_THRESHOLD = 0.40
MATCH_MARGIN = 0.05             # best person must beat the runner-up by this much
LEARN_MIN_SCORE = 0.50          # only learn from confident matches (no gallery pollution)
LEARN_MIN_MARGIN = 0.10
LEARN_MAX_SIMILARITY = 0.80     # ...and only if the sample adds variety
MAX_EMBEDDINGS_PER_PERSON = 30
DUPLICATE_SCORE = 0.33

SCHEMA = """
CREATE TABLE IF NOT EXISTS persons (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT,
    created_at  REAL NOT NULL,
    last_seen   REAL NOT NULL,
    seen_count  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sightings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    seen_at     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    track_id    INTEGER,
    kind        TEXT NOT NULL,          -- enter | exit | zone_enter | zone_exit
    zone        TEXT,
    at          REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_at ON events(at);
"""


class FaceDB:
    def __init__(self, path: str = "faces.db", check_same_thread: bool = True):
        self.conn = sqlite3.connect(path, timeout=5, check_same_thread=check_same_thread)
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(events)")}
        if "subject" not in cols:   # migration: events can now describe objects too
            self.conn.execute("ALTER TABLE events ADD COLUMN subject TEXT")
            self.conn.commit()
        self._load()
        self._data_version = self._dv()

    def _dv(self) -> int:
        return self.conn.execute("PRAGMA data_version").fetchone()[0]

    def refresh_if_changed(self) -> bool:
        """Reload if ANOTHER process (e.g. the dashboard) committed changes."""
        v = self._dv()
        if v != self._data_version:
            self._data_version = v
            self._load()
            return True
        return False

    # ---------- in-memory index ----------
    def _load(self) -> None:
        rows = self.conn.execute("SELECT person_id, vector FROM embeddings").fetchall()
        self.owner = np.array([r[0] for r in rows], dtype=np.int64)
        self.matrix = (np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
                       if rows else np.empty((0, 128), dtype=np.float32))
        self.names = dict(self.conn.execute("SELECT id, name FROM persons").fetchall())

    def rank(self, emb: np.ndarray):
        """(best_person_id, score, margin) without applying the threshold."""
        return best_two(rank(self.matrix, self.owner, emb))

    def match(self, emb: np.ndarray) -> tuple[int | None, float]:
        """Best (person_id, score) if confident, else (None, best_score)."""
        pid, score, margin = self.rank(emb)
        if pid is not None and score >= MATCH_THRESHOLD and margin >= MATCH_MARGIN:
            return pid, score
        return None, score

    def duplicates(self) -> list[tuple[int, int, float]]:
        return duplicate_pairs(self.matrix, self.owner, DUPLICATE_SCORE)

    # ---------- writes ----------
    def _insert_embedding(self, person_id: int, emb: np.ndarray) -> None:
        self.conn.execute(
            "INSERT INTO embeddings (person_id, vector, created_at) VALUES (?, ?, ?)",
            (person_id, emb.astype(np.float32).tobytes(), time.time()),
        )
        self.owner = np.append(self.owner, person_id)
        self.matrix = np.vstack([self.matrix, emb[None, :]])

    def enroll(self, embeddings: list[np.ndarray]) -> int:
        """Create a new person from several face vectors; returns the new person ID."""
        now = time.time()
        cur = self.conn.execute(
            "INSERT INTO persons (created_at, last_seen, seen_count) VALUES (?, ?, 0)", (now, now)
        )
        pid = cur.lastrowid
        kept = []
        for emb in embeddings:          # keep only samples that add variety
            if not kept or max(float(k @ emb) for k in kept) < LEARN_MAX_SIMILARITY:
                kept.append(emb)
                self._insert_embedding(pid, emb)
        self.conn.commit()
        self.names[pid] = None
        return pid

    def learn(self, person_id: int, emb: np.ndarray) -> bool:
        """Add a vector to a known person, but ONLY if this single sample confidently
        matches that person (protects the gallery from wrong faces) and adds variety."""
        pid, score, margin = self.rank(emb)
        if pid != person_id or score < LEARN_MIN_SCORE or margin < LEARN_MIN_MARGIN:
            return False
        mine = self.matrix[self.owner == person_id]
        if len(mine) >= MAX_EMBEDDINGS_PER_PERSON:
            return False
        if len(mine) and float(np.max(mine @ emb)) > LEARN_MAX_SIMILARITY:
            return False
        self._insert_embedding(person_id, emb)
        self.conn.commit()
        return True

    def log_sighting(self, person_id: int) -> None:
        now = time.time()
        self.conn.execute("INSERT INTO sightings (person_id, seen_at) VALUES (?, ?)", (person_id, now))
        self.conn.execute(
            "UPDATE persons SET last_seen = ?, seen_count = seen_count + 1 WHERE id = ?",
            (now, person_id),
        )
        self.conn.commit()

    def log_event(self, kind: str, person_id: int | None = None, track_id: int | None = None,
                  zone: str | None = None, subject: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO events (person_id, track_id, kind, zone, at, subject) VALUES (?, ?, ?, ?, ?, ?)",
            (person_id, track_id, kind, zone, time.time(), subject),
        )
        self.conn.commit()

    def recent_events(self, limit: int = 50) -> list[tuple]:
        return self.conn.execute(
            "SELECT e.id, e.person_id, p.name, e.track_id, e.kind, e.zone, e.at, e.subject "
            "FROM events e LEFT JOIN persons p ON p.id = e.person_id "
            "ORDER BY e.at DESC LIMIT ?", (limit,)
        ).fetchall()

    def rename(self, person_id: int, name: str) -> bool:
        cur = self.conn.execute("UPDATE persons SET name = ? WHERE id = ?", (name, person_id))
        self.conn.commit()
        if cur.rowcount:
            self.names[person_id] = name
        return bool(cur.rowcount)

    def delete(self, person_id: int) -> bool:
        cur = self.conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))
        self.conn.commit()
        self._load()
        return bool(cur.rowcount)

    def merge(self, keep_id: int, drop_id: int) -> None:
        """Same person was enrolled twice -> move everything to keep_id."""
        self.conn.execute("UPDATE embeddings SET person_id = ? WHERE person_id = ?", (keep_id, drop_id))
        self.conn.execute("UPDATE sightings SET person_id = ? WHERE person_id = ?", (keep_id, drop_id))
        self.conn.execute("UPDATE events SET person_id = ? WHERE person_id = ?", (keep_id, drop_id))
        self.conn.execute(
            "UPDATE persons SET seen_count = seen_count + "
            "(SELECT seen_count FROM persons WHERE id = ?) WHERE id = ?", (drop_id, keep_id))
        self.conn.execute("DELETE FROM persons WHERE id = ?", (drop_id,))
        self.conn.commit()
        self._load()

    def list_persons(self) -> list[tuple]:
        return self.conn.execute(
            "SELECT p.id, p.name, p.seen_count, p.created_at, p.last_seen, "
            "(SELECT COUNT(*) FROM embeddings e WHERE e.person_id = p.id) "
            "FROM persons p ORDER BY p.id"
        ).fetchall()

    def label(self, person_id: int) -> str:
        name = self.names.get(person_id)
        return f"#{person_id} {name}" if name else f"#{person_id}"
