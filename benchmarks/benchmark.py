"""Benchmark the full AI pipeline on a video file (every frame, as fast as possible).

    python benchmarks/benchmark.py --source demo.mp4
    python benchmarks/benchmark.py --source demo.mp4 --model yolov8s.pt --people-only --json out.json

Reports throughput (AI FPS), per-frame latency, how many tracks and identities were
created, how fast unknown things got identified, and identity switches per track.
Uses a temporary database so your real data/faces.db is not touched.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_tracker.paths import CONFIG_DIR  # noqa: E402


class SequentialSource:
    """Gives the pipeline every frame exactly once (no frame skipping)."""

    def __init__(self, path: str, max_frames: int | None = None):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open {path}")
        self.max_frames = max_frames
        self.frame_id, self.frame, self.ended = 0, None, False

    def read(self):
        if not self.ended:
            ok, f = self.cap.read()
            if ok and (self.max_frames is None or self.frame_id < self.max_frames):
                self.frame_id, self.frame = self.frame_id + 1, f
            else:
                self.ended = True
        return self.frame_id, self.frame


def summarize(records: list, wall_seconds: float, fps_video: float = 30.0) -> dict:
    """records: list of Snapshot. Pure function, unit-tested."""
    lat = np.array([r.latency_ms for r in records]) if records else np.zeros(1)
    tracks: dict[int, list] = {}
    first_seen, first_ident = {}, {}
    for i, r in enumerate(records):
        for p in r.people:
            tracks.setdefault(p.tid, []).append(p.ident)
            first_seen.setdefault(p.tid, i)
            if p.ident is not None:
                first_ident.setdefault(p.tid, i)
    switches = 0
    for seq in tracks.values():
        known = [x for x in seq if x is not None]
        switches += sum(1 for a, b in zip(known, known[1:]) if a != b)
    delays = [(first_ident[t] - first_seen[t]) / fps_video for t in first_ident]
    idents = {x for seq in tracks.values() for x in seq if x is not None}
    return {
        "frames": len(records),
        "ai_fps": len(records) / wall_seconds if wall_seconds else 0.0,
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "tracks": len(tracks),
        "people_identities": sum(1 for k, _ in idents if k == "P"),
        "object_identities": sum(1 for k, _ in idents if k == "O"),
        "identified_tracks": f"{len(first_ident)}/{len(tracks)}",
        "time_to_identify_s_median": float(np.median(delays)) if delays else None,
        "identity_switches": switches,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="video file")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--frames", type=int, help="stop after N frames")
    p.add_argument("--people-only", action="store_true")
    p.add_argument("--json", help="also write results to this file")
    a = p.parse_args(argv)

    from ultralytics import YOLO

    from target_tracker import setup_logging
    from target_tracker.pipeline import Pipeline
    from target_tracker.tracking import pick_device

    setup_logging("WARNING")
    src = SequentialSource(a.source, a.frames)
    fps_video = src.cap.get(cv2.CAP_PROP_FPS) or 30.0
    model = YOLO(a.model)
    device = pick_device()
    classes = [i for i, n in model.names.items() if n == "person"] if a.people_only else None
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        pipe = Pipeline(src, model, device, str(CONFIG_DIR / "tracker.yaml"), 0.1, str(Path(tmp) / "bench.db"),
                        [], sound=False, objects_dir=Path(tmp) / "objects", classes=classes,
                        on_snapshot=records.append)
        pipe.start()
        pipe.ready.wait()
        t0 = time.perf_counter()
        while not (src.ended and pipe.frames_done >= src.frame_id) and not pipe.error:
            time.sleep(0.01)
        wall = time.perf_counter() - t0
        pipe.stop()
    if pipe.error:
        raise SystemExit(pipe.error)

    res = summarize(records, wall, fps_video)
    res.update({"model": a.model, "device": device, "source": Path(a.source).name})
    print("| metric | value |\n|---|---|")
    for k, v in res.items():
        print(f"| {k} | {v:.2f} |" if isinstance(v, float) else f"| {k} | {v} |")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
