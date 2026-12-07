"""Runtime settings: configs/config.yaml, overridable from the command line."""
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from .paths import CONFIG_DIR, DB_PATH, ROOT, ZONES_PATH


@dataclass
class Config:
    source: str = "0"                 # camera index ("0") or a video file path / URL
    loop: bool = False                # restart a video file when it ends
    mirror: bool = True               # mirror the webcam image (ignored for files)
    model: str = "yolov8n.pt"         # YOLO weights; n = fastest, s/m = more accurate
    conf: float = 0.1                 # keep low: ByteTrack uses weak detections
    tracker: str = str(CONFIG_DIR / "tracker.yaml")
    people_only: bool = False         # track only the 'person' class
    db: str = str(DB_PATH)
    zones: str = str(ZONES_PATH)
    sound: bool = True
    log_level: str = "INFO"


def load_config(path: str | Path | None = None, **overrides) -> Config:
    """Defaults <- YAML file <- explicit overrides (None values are ignored)."""
    cfg = Config()
    path = Path(path) if path else CONFIG_DIR / "config.yaml"
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
        known = {f.name for f in fields(Config)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown setting(s) in {path.name}: {', '.join(sorted(unknown))}")
        for k, v in data.items():
            setattr(cfg, k, v)
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    cfg.source = str(cfg.source)
    for key in ("tracker", "db", "zones"):          # relative paths are relative to the project
        p = Path(getattr(cfg, key))
        if not p.is_absolute():
            setattr(cfg, key, str(ROOT / p))
    return cfg
