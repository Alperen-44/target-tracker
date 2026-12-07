import sys
from pathlib import Path

import numpy as np
from conftest import Identity

from target_tracker.pipeline import Person, Snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import benchmark  # noqa: E402
import evaluate_recognition  # noqa: E402


def snap(people, latency=50.0):
    return Snapshot(people=people, latency_ms=latency)


def person(tid, pid):
    return Person(tid, (0, 0, 10, 10), pid, "x", 0, 0.0, [])


def test_summarize_counts_switches_and_identification_delay():
    recs = [snap([person(1, None)])] * 3 + [snap([person(1, 1)])] * 3 + [snap([person(1, 2)])]
    r = benchmark.summarize(recs, wall_seconds=1.0, fps_video=30)
    assert r["frames"] == 7 and r["tracks"] == 1
    assert r["identity_switches"] == 1
    assert r["people_identities"] == 2
    assert abs(r["time_to_identify_s_median"] - 3 / 30) < 1e-9


def test_evaluate_recognition_separates_identities():
    vecs, owner = [], []
    for pid in (1, 2, 3):
        ident = Identity(pid)
        vecs += [ident.sample() for _ in range(6)]
        owner += [pid] * 6
    res = evaluate_recognition.evaluate(np.stack(vecs), np.array(owner), 0.40, 0.05)
    assert res["new"]["wrong"] == 0
    assert res["genuine"].min() > res["impostor"].max()
    assert "FRR" in evaluate_recognition.report(res, 0.40, 0.05, "persons")
