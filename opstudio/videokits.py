"""The video models opStudio can run with stable-diffusion.cpp (Wan family).

Like image models, a video model's file holds only the diffusion model; it also
needs a text encoder (umt5-xxl) and a VAE, and Wan 2.1's image-to-video model a
CLIP vision encoder. Each kit names the sd-server recipe that wires them together.
Unlike image models these are a short curated list (picked to fit a 10 GB GPU,
with sd-server's --offload-to-cpu), downloaded from the Video tab itself.

Companions are shared between kits and with nothing else, so each is downloaded
once. All files are ungated on Hugging Face. Sizes are approximate (GB).
"""
import re
from dataclasses import dataclass

from .imagekits import Part

UMT5 = Part("t5xxl", "text_encoders", "city96/umt5-xxl-encoder-gguf",
            "umt5-xxl-encoder-Q5_K_M.gguf", 4.2, "umt5-xxl text encoder")
WAN21_VAE = Part("vae", "vae", "Comfy-Org/Wan-2.1",
                 "split_files/vae/wan_2.1_vae.safetensors", 0.25, "Wan 2.1 VAE")
WAN22_VAE = Part("vae", "vae", "Comfy-Org/Wan-2.2",
                 "split_files/vae/wan2.2_vae.safetensors", 1.4, "Wan 2.2 VAE")
CLIP_VISION_H = Part("clip_vision", "clip_vision", "Comfy-Org/Wan-2.1",
                     "split_files/clip_vision/clip_vision_h.safetensors", 1.3,
                     "CLIP vision encoder")


@dataclass(frozen=True)
class VideoKit:
    key: str            # short id, also the model's folder name
    recipe: str         # sd-server built-in recipe id
    name: str
    repo: str           # the diffusion model's Hugging Face repo
    file: str           # its path in the repo
    gb: float
    parts: tuple
    picture: str = "optional"   # "none", "optional" or "required": a start picture
    width: int = 832
    height: int = 480
    size_multiple: int = 16
    frames: int = 33            # Wan wants 4n+1
    fps: int = 16
    steps: int = 20
    cfg: float = 6.0
    flow_shift: float = 3.0
    note: str = ""

    @property
    def local_name(self):
        return self.file.split("/")[-1]

    @property
    def total_gb(self):
        return self.gb + sum(p.gb for p in self.parts)


KITS = (
    VideoKit("wan22-ti2v-5b", "wan22-ti2v-5b", "Wan 2.2 TI2V 5B",
             "QuantStack/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf", 3.4,
             (UMT5, WAN22_VAE), picture="optional", width=832, height=480,
             size_multiple=32, frames=49, fps=24, steps=20, cfg=5.0, flow_shift=5.0,
             note="The best all-rounder for a 10 GB GPU: text to video, or bring a "
                  "picture to animate. Makes 24 fps video."),
    VideoKit("wan21-t2v-1.3b", "wan21-t2v", "Wan 2.1 T2V 1.3B",
             "Comfy-Org/Wan-2.1", "split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
             2.8, (UMT5, WAN21_VAE), picture="none", frames=33, fps=16, steps=20,
             cfg=6.0, flow_shift=3.0,
             note="Small and the fastest: good for trying ideas. Text to video only."),
    VideoKit("wan21-i2v-14b-480p", "wan21-i2v", "Wan 2.1 I2V 14B 480p",
             "city96/Wan2.1-I2V-14B-480P-gguf", "wan2.1-i2v-14b-480p-Q3_K_M.gguf", 8.6,
             (UMT5, WAN21_VAE, CLIP_VISION_H), picture="required", frames=33, fps=16,
             steps=20, cfg=6.0, flow_shift=3.0,
             note="Animates a picture you give it, with the best motion of these three. "
                  "Large: much of it runs from system RAM, so it's slow (32 GB RAM or "
                  "more recommended)."),
)


def by_key(key):
    return next((k for k in KITS if k.key == key), None)


def by_file(name):
    return next((k for k in KITS if k.local_name == name), None)


_QUANT = re.compile(r"[-.](?:i?q\d[\w-]*|f16|bf16|f32|fp16|fp8[\w-]*)$")


def stem(name):
    """A model file's name without folder, extension or quantization, lowercased:
    Wan2.2-TI2V-5B-Q8_0.gguf and Wan2.2-TI2V-5B-Q4_K_M.gguf are both
    "wan2.2-ti2v-5b" ("_" counts as "-"). Repo names work too ("…-GGUF" is dropped)."""
    s = str(name or "").replace("\\", "/").split("/")[-1].lower()
    for ext in (".gguf", ".safetensors"):
        if s.endswith(ext):
            s = s[:-len(ext)]
    s = s.replace("_", "-")
    if s.endswith("-gguf"):
        s = s[:-5]
    return _QUANT.sub("", s)


def for_file(name):
    """The kit whose model this file is, in any quantization, or None."""
    want = stem(name)
    return next((k for k in KITS if stem(k.local_name) == want), None)


def for_repo(repo):
    """The kit for a Hugging Face repo of one of these models (any uploader), or None."""
    if not repo:
        return None
    exact = next((k for k in KITS if k.repo.lower() == str(repo).lower()
                  and k.file.endswith(".gguf")), None)
    return exact or for_file(repo)


def names():
    return ", ".join(k.name for k in KITS)
