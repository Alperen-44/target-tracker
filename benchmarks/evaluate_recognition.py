"""Measure face/object recognition quality on YOUR database (leave-one-out).

Every stored sample is used once as a query against the rest of the gallery:
  genuine score  = score against its own identity (should be high)
  impostor score = score against every other identity (should be low)

Reports the score distributions, FAR/FRR per threshold, and identification
accuracy of the current rule (top-3 mean + margin) vs. the naive rule
(single best sample), so threshold choices are backed by data.

    python benchmarks/evaluate_recognition.py                 # data/faces.db, people
    python benchmarks/evaluate_recognition.py --kind objects
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_tracker import face_db, object_db  # noqa: E402
from target_tracker.gallery import best_two, rank  # noqa: E402
from target_tracker.paths import DB_PATH  # noqa: E402


def load(db: str, kind: str):
    table, col = ("embeddings", "person_id") if kind == "persons" else ("object_embeddings", "object_id")
    rows = sqlite3.connect(db).execute(f"SELECT {col}, vector FROM {table}").fetchall()
    if not rows:
        raise SystemExit("No samples in the database yet.")
    owner = np.array([r[0] for r in rows])
    matrix = np.stack([np.frombuffer(r[1], np.float32) for r in rows])
    return matrix, owner


def evaluate(matrix, owner, threshold: float, margin: float) -> dict:
    ids = np.unique(owner)
    genuine, impostor = [], []
    new = {"correct": 0, "wrong": 0, "unsure": 0}
    naive = {"correct": 0, "wrong": 0, "unsure": 0}
    for i in range(len(matrix)):
        keep = np.ones(len(matrix), bool)
        keep[i] = False
        M, own, q, truth = matrix[keep], owner[keep], matrix[i], owner[i]
        if not (own == truth).any():
            continue                                    # identity with a single sample
        r = rank(M, own, q)
        scores = dict(r)
        genuine.append(scores[truth])
        impostor += [s for k, s in r if k != truth]

        best, s, m = best_two(r)                        # current rule
        key = "unsure" if (s < threshold or m < margin) else ("correct" if best == truth else "wrong")
        new[key] += 1

        sims = M @ q                                    # naive rule: single best sample
        j = int(np.argmax(sims))
        key = "unsure" if sims[j] < threshold else ("correct" if own[j] == truth else "wrong")
        naive[key] += 1
    return {"identities": len(ids), "samples": len(matrix), "genuine": np.array(genuine),
            "impostor": np.array(impostor), "new": new, "naive": naive}


def report(res: dict, threshold: float, margin: float, kind: str) -> str:
    g, im = res["genuine"], res["impostor"]
    lines = [f"## Recognition quality ({kind}: {res['identities']} identities, {res['samples']} samples)", "",
             "| | min | 10th pct | median | max |", "|---|---|---|---|---|",
             f"| genuine score | {g.min():.3f} | {np.percentile(g, 10):.3f} | {np.median(g):.3f} | {g.max():.3f} |",
             f"| impostor score | {im.min():.3f} | {np.percentile(im, 90):.3f} | {np.median(im):.3f} "
             f"| {im.max():.3f} |",
             "", "| threshold | false reject (FRR) | false accept (FAR) |", "|---|---|---|"]
    for t in sorted({round(threshold - 0.06, 2), round(threshold - 0.03, 2), threshold, round(threshold + 0.04, 2)}):
        lines.append(f"| {t:.2f} | {(g < t).mean():.1%} | {(im >= t).mean():.2%} |")
    n = sum(res["new"].values())
    lines += ["", f"| rule (threshold {threshold}) | correct | wrong | unsure (keeps looking) |", "|---|---|---|---|"]
    for name, k in (("single best sample (naive)", "naive"), (f"top-3 mean + margin {margin}", "new")):
        c = res[k]
        lines.append(f"| {name} | {c['correct']}/{n} | {c['wrong']} | {c['unsure']} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(DB_PATH))
    p.add_argument("--kind", choices=["persons", "objects"], default="persons")
    a = p.parse_args(argv)
    mod = face_db if a.kind == "persons" else object_db
    matrix, owner = load(a.db, a.kind)
    res = evaluate(matrix, owner, mod.MATCH_THRESHOLD, mod.MATCH_MARGIN)
    print(report(res, mod.MATCH_THRESHOLD, mod.MATCH_MARGIN, a.kind))


if __name__ == "__main__":
    main()
