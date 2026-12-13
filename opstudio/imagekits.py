"""The image-generation model families opStudio can run with stable-diffusion.cpp.

An image model's GGUF holds only the diffusion model ("denoiser"). To paint it
also needs a text encoder (reads the prompt) and a VAE (turns the result into
pixels). Each kit names the sd-server recipe that wires them together and the
companion files to download with it. Companions are shared: e.g. Qwen-Image 2.1
and its Turbo version use the same text encoder and VAE, downloaded once.

Every companion below is an ungated Hugging Face file, so no token is needed.
Sizes are approximate (GB) and only used for messages.
"""
import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Part:
    slot: str           # sd-server recipe slot, e.g. "llm", "vae", "clip_l"
    category: str       # folder under image-models/ that the slot searches
    repo: str
    file: str           # path inside the repo
    gb: float
    label: str          # shown to people

    @property
    def local(self):
        """Path under image-models/, e.g. vae/qwen_image_2.1_vae_bf16.safetensors."""
        return f"{self.category}/{self.file.split('/')[-1]}"


@dataclass(frozen=True)
class Kit:
    recipe: str         # sd-server built-in recipe id
    name: str
    patterns: tuple     # normalized name fragments that identify the family
    parts: tuple = field(default_factory=tuple)
    steps: int = 20
    cfg: float = 1.0
    size: int = 1024
    size_multiple: int = 64
    fixed_steps: bool = False    # the recipe's own sigma schedule decides the steps
    note: str = ""


QWEN_TE = Part("llm", "text_encoders", "Qwen/Qwen3-VL-8B-Instruct-GGUF",
               "Qwen3VL-8B-Instruct-Q4_K_M.gguf", 5.0, "Qwen3-VL-8B text encoder")
QWEN21_VAE = Part("vae", "vae", "Comfy-Org/Qwen-Image-2.1",
                  "vae/qwen_image_2.1_vae_bf16.safetensors", 0.7, "Qwen-Image 2.1 VAE")
FLUX_VAE = Part("vae", "vae", "Comfy-Org/z_image_turbo",       # the FLUX "ae", ungated copy
                "split_files/vae/ae.safetensors", 0.3, "FLUX VAE")
QWEN3_4B_TE = Part("llm", "text_encoders", "unsloth/Qwen3-4B-Instruct-2507-GGUF",
                   "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2.5, "Qwen3-4B text encoder")
CLIP_L = Part("clip_l", "text_encoders", "comfyanonymous/flux_text_encoders",
              "clip_l.safetensors", 0.25, "CLIP-L text encoder")
T5XXL = Part("t5xxl", "text_encoders", "comfyanonymous/flux_text_encoders",
             "t5xxl_fp16.safetensors", 9.8, "T5-XXL text encoder")

# Checked in order: put the more specific names first.
KITS = (
    Kit("qwen-image-21-turbo", "Qwen-Image 2.1 Turbo", ("qwen-image-2.1-turbo",),
        (QWEN_TE, QWEN21_VAE), steps=8, cfg=1.0, size_multiple=32, fixed_steps=True,
        note="Turbo paints in a fixed 8 steps."),
    Kit("qwen-image-21", "Qwen-Image 2.1", ("qwen-image-2.1",),
        (QWEN_TE, QWEN21_VAE), steps=20, cfg=1.0, size_multiple=32),
    Kit("z-image-turbo", "Z-Image Turbo", ("z-image-turbo",),
        (QWEN3_4B_TE, FLUX_VAE), steps=9, cfg=1.0, size_multiple=16),
    Kit("flux1-schnell", "FLUX.1 schnell", ("flux.1-schnell", "flux1-schnell"),
        (CLIP_L, T5XXL, FLUX_VAE), steps=4, cfg=1.0, size_multiple=16,
        note="Its T5 text encoder is large (about 10 GB): it runs from system RAM."),
    Kit("flux1-dev", "FLUX.1 dev", ("flux.1-dev", "flux1-dev"),
        (CLIP_L, T5XXL, FLUX_VAE), steps=20, cfg=1.0, size_multiple=16,
        note="Its T5 text encoder is large (about 10 GB): it runs from system RAM."),
)

# Variants that need extra inputs or different recipes (editing, control, LoRAs).
EXCLUDE = ("edit", "kontext", "fill", "canny", "depth", "controlnet", "control-net",
           "lora", "inpaint", "redux", "layered", "ip-adapter")


def _norm(text):
    """Lowercase, '_' and spaces to '-', so qwen_image_2.1 matches qwen-image-2.1."""
    return re.sub(r"[_\s]+", "-", (text or "").lower())


def kit_for(*names):
    """The kit for a model, from its repo id, base model and/or file name; or None."""
    texts = [_norm(n) for n in names if n]
    if not texts or any(x in t for t in texts for x in EXCLUDE):
        return None
    for kit in KITS:
        if any(p in t for t in texts for p in kit.patterns):
            return kit
    return None


def by_recipe(recipe):
    return next((k for k in KITS if k.recipe == recipe), None)


def supported_names():
    return ", ".join(k.name for k in KITS)
