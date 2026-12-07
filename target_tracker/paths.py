"""Project paths and the one-time move of older data files into data/."""
import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"          # personal data: never committed (see .gitignore)
MODELS_DIR = ROOT / "models"      # downloaded model files: never committed
CONFIG_DIR = ROOT / "configs"

DB_PATH = DATA_DIR / "faces.db"
FACES_DIR = DATA_DIR / "faces"
OBJECTS_DIR = DATA_DIR / "objects"
ZONES_PATH = DATA_DIR / "zones.json"

_LEGACY = ["faces.db", "faces.db-wal", "faces.db-shm", "faces", "objects", "zones.json"]


def migrate_legacy_layout() -> None:
    """Earlier versions kept data in the project root; move it to data/ once."""
    DATA_DIR.mkdir(exist_ok=True)
    if DB_PATH.exists():
        return
    moved = []
    for name in _LEGACY:
        src = ROOT / name
        if src.exists() and not (DATA_DIR / name).exists():
            shutil.move(str(src), str(DATA_DIR / name))
            moved.append(name)
    if moved:
        log.info("Moved existing data into data/: %s", ", ".join(moved))
