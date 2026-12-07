# Target Tracker

[![CI](https://github.com/Alperen-44/target-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/Alperen-44/target-tracker/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Real-time **detect → track → recognize** system for a webcam or video file.
People are identified by their **face**, everything else (80 object classes: phone, cup, bag, cat…) by its
**appearance**. Both are remembered in a local database, so the same person or object gets the **same ID
after a restart**. Includes zone alerts, an event log, a smooth 30 FPS overlay and a web dashboard.

![Screen layout](docs/screenshot.png)
<sub>Screen layout, rendered with public-domain sample images.</sub>

## Features

- **Detection & tracking**: YOLOv8 + ByteTrack, plus a stable-ID layer that hides tracker ID switches
- **Face recognition**: OpenCV YuNet (detection) + SFace (128-d embeddings), persistent SQLite gallery
- **Object re-identification**: MobileNetV2 + HSV color fingerprint, compared only within the same class
- **Robust decisions**: multi-frame averaging, top-3 scoring, margin over the runner-up, a "keep looking"
  zone instead of guessing, and gated learning so wrong samples never pollute the gallery
- **Target lock**: click anything; the lock follows the *identity*, even after it leaves and comes back
- **Zones & events**: draw polygons, get alerts on entry; enter/exit history stored in the database
- **Smooth UI**: camera, AI and UI run on separate threads; boxes are motion-predicted between AI
  updates and drawn with sub-pixel precision
- **Web dashboard** (FastAPI): browse, name, merge and delete people/objects; duplicate suggestions;
  live event feed
- **Best photo per identity**: chosen by sharpness, size, frontal pose and lighting; eyes auto-leveled

## Architecture

```mermaid
flowchart LR
    S[Webcam / video] --> C[Capture thread]
    subgraph AI [AI thread]
        Y[YOLOv8 detection] --> T[ByteTrack + stable IDs]
        T -->|person| F[YuNet + SFace]
        T -->|object| O[MobileNetV2 + color]
        F --> G[(SQLite gallery)]
        O --> G
        T --> E[Zones & events]
    end
    C -->|frames| Y
    C -->|newest frame| U[UI thread: HUD at 30 FPS]
    AI -->|latest snapshot| U
    G --- D[FastAPI dashboard]
```

The UI never waits for the AI: it draws the newest camera frame with the latest AI result and predicts
box motion in between, so video stays fluid even when inference runs at ~15 FPS.

### How an identity is decided

1. A new track collects embeddings over a few frames (faces only if ≥ 44 px and frontal enough).
2. The **average** of those samples is scored against every known identity as the **mean of its
   top-3** similarities. A single lucky or bad stored sample cannot decide alone.
3. Match only if `score ≥ 0.40` **and** it beats the second-best identity by `≥ 0.05`.
   Clearly unknown (`< 0.28`) → enrolled as new. In between → keep looking (up to 16 samples).
4. A known identity only learns a new sample when that sample alone is a confident match, so the
   gallery stays clean over time.

## Results

**Face recognition threshold**, measured with `benchmarks/evaluate_recognition.py` on a real webcam
gallery (4 people, 47 samples, leave-one-out):

| | min | median | max |
|---|---|---|---|
| same person (genuine) | **0.412** | 0.653 | 0.726 |
| different person (impostor) | -0.041 | 0.149 | **0.379** |

| threshold | false reject | false accept |
|---|---|---|
| 0.34 | 0.0 % | 1.42 % |
| 0.37 | 0.0 % | 0.71 % |
| **0.40 (used)** | **0.0 %** | **0.00 %** |
| 0.44 | 2.1 % | 0.00 % |

Genuine and impostor scores do not overlap, and 0.40 sits in the gap between them. The gap is small
(0.379 vs 0.412), which is why the margin rule and multi-frame averaging are used on live frames.

**Object fingerprint**: the same object scores ≥ 0.71 across crops, lighting and flips; different objects,
including a recolored copy of the same cup, score ≤ 0.48. The match threshold is 0.68.

**Speed** (MacBook Air, Apple Silicon, `yolov8n`, MPS): the display runs at the camera's 30 FPS and
detection + tracking at about 15 FPS. Reproduce on any video:

```bash
python benchmarks/benchmark.py --source your_video.mp4
```

It reports AI FPS, p50/p95 latency, tracks, identities, time-to-identify and identity switches.

## Quick start

```bash
git clone https://github.com/Alperen-44/target-tracker.git
cd target-tracker
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .

python -m target_tracker                                # webcam
python -m target_tracker --source video.mp4 --loop      # video file
python -m target_tracker --people-only                  # ignore objects
```

Model files (~60 MB) are downloaded on first run into `models/`. Dashboard, in a second terminal:

```bash
uvicorn target_tracker.dashboard:app --port 8000        # open http://localhost:8000
```

Settings live in [`configs/config.yaml`](configs/config.yaml); every value can be overridden on the
command line. The database can also be managed from the terminal:

```bash
python -m target_tracker.manage list | rename 3 Alperen | rename O2 "My phone" | duplicates | events
```

### Controls

| Key | Action |
|---|---|
| click | lock a person/object as target |
| `n` | name the locked target |
| `c` | clear target |
| `z` | draw a zone (click corners, `z`/Enter to finish) |
| `x` | delete all zones |
| `t` / `f` | toggle trails / face boxes |
| `q` | quit |

## Project structure

```
target_tracker/        the application package
  app.py               entry point: window, keys, mouse
  pipeline.py          AI thread: detect -> track -> identify -> events
  camera.py            threaded webcam / video reader
  tracking.py          stable IDs, target lock
  face_*.py            face engine, database, identity decisions, best photo
  object_*.py          object fingerprint, database, identity decisions
  gallery.py           shared top-3 / margin matching
  events.py, zones.py  zone alerts and enter/exit log
  hud.py               the on-screen display
  dashboard.py         FastAPI web dashboard (+ static/index.html)
configs/               config.yaml, tracker.yaml
benchmarks/            speed benchmark, recognition evaluation
examples/              step-by-step learning scripts (camera -> detection -> tracking -> faces)
tests/                 pytest suite (runs without any model files)
```

## Testing

```bash
pip install -e ".[dev]"
pytest          # unit + integration tests; AI engines are replaced by fakes
ruff check .
```

CI runs lint and tests on Python 3.10 and 3.12 for every push.

## Limitations

- Two objects that look identical (same model, same color) cannot be told apart.
- Face recognition needs a reasonably frontal face of at least ~44 px; the screen tells the user to
  come closer or face the camera.
- Very similar-looking people, twins, or strong changes (mask, heavy makeup) can be confused or not
  recognized. The system prefers "keep looking" over a wrong guess.
- The threshold was calibrated on a small gallery; re-run `evaluate_recognition.py` on your own data.

## Privacy

Face data is biometric personal data (KVKK in Turkey, GDPR in the EU).

- Use the system only with people who have **given consent**.
- Everything stays **local**: the database and photos live in `data/`, which is git-ignored and never
  uploaded. Nothing is sent to any server.
- Anyone can be removed completely (vectors, photos, history): from the dashboard or with
  `python -m target_tracker.manage delete <id>`.

## License

[MIT](LICENSE) © 2026 Alperen Artuç
