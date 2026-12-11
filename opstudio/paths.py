"""Where opStudio keeps its files. Override with OPSTUDIO_HOME / OPSTUDIO_MODELS."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("OPSTUDIO_HOME", ROOT))
MODELS = Path(os.environ.get("OPSTUDIO_MODELS", HOME / "models"))
CHATS = HOME / "chats"
BIN = HOME / "bin"
LOGS = HOME / "logs"


def ensure():
    for p in (MODELS, CHATS, BIN, LOGS):
        p.mkdir(parents=True, exist_ok=True)
