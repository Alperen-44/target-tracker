"""Persistent object database, in the same SQLite file as the faces.

objects            : one row per remembered object (class, optional name, stats)
object_embeddings  : several appearance vectors per object
Matching only compares objects of the SAME class (a cup is never matched to a phone).
"""
import sqlite3
import time

import numpy as np

from .gallery import best_two, duplicate_pairs, rank

MATCH_THRESHOLD = 0.68
MATCH_MARGIN = 0.05
UNSURE_BELOW = 0.55          # below this: clearly a new object
LEARN_MIN_SCORE = 0.78
LEARN_MAX_SIMILARITY = 0.92
MAX_EMBEDDINGS = 20
DUPLICATE_SCORE = 0.70

SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    class_name  TEXT NOT NULL,
    name        TEXT,
    created_at  REAL NOT NULL,
    last_seen   REAL NOT NULL,
    seen_count  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS object_embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id   INTEGER NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,
    created_at  REAL NOT NULL
);
"""


class ObjectDB:
    def __init__(self, path: str = "faces.db", check_same_thread: bool = True):
        self.conn = sqlite3.connect(path, timeout=5, check_same_thread=check_same_thread)
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._load()
        self._data_version = self._dv()

    def _dv(self) -> int:
        return self.conn.execute("PRAGMA data_version").fetchone()[0]

    def refresh_if_changed(self) -> bool:
        v = self._dv()
        if v != self._data_version:
            self._data_version = v
            self._load()
            return True
        return False

    def _load(self) -> None:
        rows = self.conn.execute("SELECT object_id, vector FROM object_embeddings").fetchall()
        self.owner = np.array([r[0] for r in rows], dtype=np.int64)
        self.matrix = (np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
                       if rows else np.empty((0, 1), dtype=np.float32))
        self.info = {oid: (cls, name) for oid, cls, name in
                     self.conn.execute("SELECT id, class_name, name FROM objects")}

    def _of_class(self, cls: str) -> set[int]:
        return {oid for oid, (c, _) in self.info.items() if c == cls}

    def rank(self, emb, cls: str):
        if len(self.matrix) == 0 or self.matrix.shape[1] != emb.shape[0]:
            return None, 0.0, 1.0
        return best_two(rank(self.matrix, self.owner, emb, allowed=self._of_class(cls)))

    def _insert(self, oid: int, emb) -> None:
        self.conn.execute("INSERT INTO object_embeddings (object_id, vector, created_at) VALUES (?, ?, ?)",
                          (oid, emb.astype(np.float32).tobytes(), time.time()))
        if len(self.matrix) == 0 or self.matrix.shape[1] != emb.shape[0]:
            self.matrix = emb[None, :].astype(np.float32)
            self.owner = np.array([oid])
        else:
            self.matrix = np.vstack([self.matrix, emb[None, :]])
            self.owner = np.append(self.owner, oid)

    def enroll(self, cls: str, embeddings) -> int:
        now = time.time()
        oid = self.conn.execute(
            "INSERT INTO objects (class_name, created_at, last_seen, seen_count) VALUES (?, ?, ?, 0)",
            (cls, now, now)).lastrowid
        kept = []
        for e in embeddings:
            if not kept or max(float(k @ e) for k in kept) < LEARN_MAX_SIMILARITY:
                kept.append(e)
                self._insert(oid, e)
        self.conn.commit()
        self.info[oid] = (cls, None)
        return oid

    def learn(self, oid: int, emb, cls: str) -> bool:
        best, score, _ = self.rank(emb, cls)
        if best != oid or score < LEARN_MIN_SCORE:
            return False
        mine = self.matrix[self.owner == oid]
        if len(mine) >= MAX_EMBEDDINGS or float(np.max(mine @ emb)) > LEARN_MAX_SIMILARITY:
            return False
        self._insert(oid, emb)
        self.conn.commit()
        return True

    def seen(self, oid: int) -> None:
        self.conn.execute("UPDATE objects SET last_seen = ?, seen_count = seen_count + 1 WHERE id = ?",
                          (time.time(), oid))
        self.conn.commit()

    def rename(self, oid: int, name: str) -> bool:
        cur = self.conn.execute("UPDATE objects SET name = ? WHERE id = ?", (name, oid))
        self.conn.commit()
        if cur.rowcount:
            self.info[oid] = (self.info[oid][0], name)
        return bool(cur.rowcount)

    def delete(self, oid: int) -> bool:
        cur = self.conn.execute("DELETE FROM objects WHERE id = ?", (oid,))
        self.conn.commit()
        self._load()
        return bool(cur.rowcount)

    def merge(self, keep: int, drop: int) -> None:
        self.conn.execute("UPDATE object_embeddings SET object_id = ? WHERE object_id = ?", (keep, drop))
        self.conn.execute("UPDATE objects SET seen_count = seen_count + "
                          "(SELECT seen_count FROM objects WHERE id = ?) WHERE id = ?", (drop, keep))
        self.conn.execute("DELETE FROM objects WHERE id = ?", (drop,))
        self.conn.commit()
        self._load()

    def list_objects(self) -> list[tuple]:
        return self.conn.execute(
            "SELECT o.id, o.class_name, o.name, o.seen_count, o.created_at, o.last_seen, "
            "(SELECT COUNT(*) FROM object_embeddings e WHERE e.object_id = o.id) "
            "FROM objects o ORDER BY o.id").fetchall()

    def duplicates(self) -> list[tuple[int, int, float]]:
        out = []
        for cls in {c for c, _ in self.info.values()}:
            ids = self._of_class(cls)
            mask = np.isin(self.owner, list(ids))
            out += duplicate_pairs(self.matrix[mask], self.owner[mask], DUPLICATE_SCORE)
        return sorted(out, key=lambda t: -t[2])

    def label(self, oid: int) -> str:
        cls, name = self.info.get(oid, ("object", None))
        return f"{name} (O{oid})" if name else f"{cls} O{oid}"
