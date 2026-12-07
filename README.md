# Target Tracker

Real-time **detect → track → recognize** pipeline on a webcam, built with OpenCV and YOLO.
People are identified by face, any other object (80 COCO classes) by appearance; both are remembered across runs.

## Roadmap
- [x] Step 1 – Webcam capture + FPS
- [x] Step 2 – Object detection (YOLO)
- [x] Step 3 – Multi-object tracking with persistent IDs (ByteTrack) + click-to-lock target, tuned tracker, ID-switch handoff
- [x] Step 4 – Face recognition (OpenCV YuNet + SFace) with a persistent SQLite face database
- [x] Step 5 – Zone alerts, enter/exit event log, FastAPI web dashboard

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python step1_camera.py                 # camera + FPS
python step2_detect.py                 # detect people
python step2_detect.py --classes "person,cell phone,bottle"
python step2_detect.py --classes all --model yolov8s.pt
python step3_track.py                  # track + click to lock a target
python step4_recognize.py              # track + recognize faces, remembered in faces.db
python manage_faces.py list            # list / rename / merge / delete known people

# Full app (step 5) + dashboard in a second terminal
python step5_app.py
uvicorn dashboard:app --port 8000      # open http://localhost:8000
```

## Architecture
```
webcam -> YOLO (person detection) -> ByteTrack + stable-ID layer (tracking)
       -> people:  YuNet face detection -> SFace embedding  \
       -> objects: MobileNetV2 + color histogram fingerprint -> SQLite DB (recognition, top-3 scoring + margin)
       -> zones + event log -> FastAPI dashboard
```
The app runs on three threads: camera capture (~30 fps), AI pipeline (as fast as the
model allows) and UI. The UI draws the newest camera frame with the latest AI results and
smooths boxes between AI updates, so video stays fluid even when inference is slower.

## Privacy
Face recognition only uses faces of people who gave consent. No face data is committed to this repository.
