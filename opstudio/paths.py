"""Where opStudio keeps its files. Override with OPSTUDIO_HOME / OPSTUDIO_MODELS /
OPSTUDIO_IMAGE_MODELS."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("OPSTUDIO_HOME", ROOT))
MODELS = Path(os.environ.get("OPSTUDIO_MODELS", HOME / "models"))
# Image-generation models live apart from chat models, sorted into the folders
# stable-diffusion.cpp's server expects (diffusion_models/, text_encoders/, vae/).
IMAGE_MODELS = Path(os.environ.get("OPSTUDIO_IMAGE_MODELS", HOME / "image-models"))
IMAGES = HOME / "images"          # generated pictures
VIDEOS = HOME / "videos"          # generated videos
CHATS = HOME / "chats"
BIN = HOME / "bin"
LOGS = HOME / "logs"
CERTS = HOME / "certs"     # the HTTPS certificate for the network page


def ensure():
    for p in (MODELS, IMAGE_MODELS, IMAGES, CHATS, BIN, LOGS):
        p.mkdir(parents=True, exist_ok=True)
