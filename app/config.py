"""Central place for every file path, so nothing depends on the folder you launch from."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"

DATASET_CSV = DATA_DIR / "dataset.csv"                 # collected landmarks (63 features + label + session)
GESTURE_MODEL = MODEL_DIR / "gesture_model.joblib"     # trained classifier (+ use_z flag + class names)
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"        # MediaPipe model bundle (downloaded, not committed)

ENV_FILE = ROOT / ".env"                               # Spotify credentials (never committed)
TOKEN_FILE = ROOT / "tokens.json"                      # Spotify access/refresh tokens (never committed)

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)