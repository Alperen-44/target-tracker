"""Shared test helpers: synthetic identity vectors and fake AI engines (no model files needed)."""
import numpy as np
import pytest


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


class Identity:
    """A synthetic person/object: a random 'true' direction + noisy samples around it.

    With spread=0.8 two samples of the same identity have cosine ~0.6 and two different
    identities ~0.0, which mirrors the real SFace numbers measured on webcam data.
    """

    def __init__(self, seed: int, dim: int = 128, spread: float = 0.8):
        self.rng = np.random.default_rng(seed)
        self.base = unit(self.rng.normal(size=dim))
        self.dim, self.spread = dim, spread

    def sample(self):
        noise = self.rng.normal(size=self.dim) * self.spread / np.sqrt(self.dim)
        return unit(self.base + noise)


class FakeFaceEngine:
    """detect() returns the faces in self.faces; embed() returns a sample of the identity
    registered for that face's x position."""

    def __init__(self):
        self.faces: list[np.ndarray] = []
        self.who: dict[int, Identity] = {}

    def show(self, identity: Identity, box, score: float = 0.95):
        x1, y1, x2, y2 = box
        row = np.zeros(15, np.float32)
        row[:4] = (x1, y1, x2 - x1, y2 - y1)
        row[14] = score
        self.faces.append(row)
        self.who[int(x1)] = identity

    def clear(self):
        self.faces.clear()

    def detect(self, frame):
        return np.array(self.faces, np.float32).reshape(-1, 15)

    def embed(self, frame, face):
        return self.who[int(face[0])].sample()


class FakeObjectEngine:
    def __init__(self):
        self.who: dict[int, Identity] = {}

    def show(self, identity: Identity, box):
        self.who[int(box[0])] = identity

    def embed(self, frame, box):
        return self.who[int(box[0])].sample()

    # static helpers used for photos
    from target_tracker.object_engine import ObjectEngine as _OE
    crop = staticmethod(_OE.crop)
    sharpness = staticmethod(_OE.sharpness)


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def frame():
    return np.full((720, 1280, 3), 90, np.uint8)
