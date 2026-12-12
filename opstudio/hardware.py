"""GPU detection and a rough "will this model fit in VRAM?" estimate."""
import os
import shutil
import subprocess
from dataclasses import dataclass

GIB = 1024 ** 3
OS_RESERVE_GB = 0.8   # VRAM the Windows desktop and other apps typically hold


@dataclass
class GPU:
    name: str
    total_gb: float
    free_gb: float


def no_window():
    """subprocess kwargs that stop a console window flashing up on Windows."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def detect_gpu():
    """First NVIDIA GPU via nvidia-smi (ships with the driver), or None."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, **no_window(),
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < 3:
        return None
    try:   # nvidia-smi reports MiB
        return GPU(parts[0], float(parts[1]) / 1024, float(parts[2]) / 1024)
    except ValueError:
        return None


def estimate_need_gb(file_bytes, n_ctx):
    """Weights + KV cache + runtime overhead, in GB.

    The KV cache depends on the architecture, which we don't know without
    reading the GGUF header; scaling it with file size is a decent heuristic
    (an 8B Q4 model needs roughly 1 GB per 8k tokens of context).
    """
    weights = file_bytes / GIB
    kv_per_1k = min(0.25, max(0.03, weights * 0.02))
    return weights + kv_per_1k * n_ctx / 1024 + 0.4


def fit_badge(need_gb, gpu):
    """(emoji, short text) describing how well a model fits on this GPU."""
    if gpu is None:
        return "❔", "unknown (no NVIDIA GPU detected)"
    avail = gpu.total_gb - OS_RESERVE_GB
    if need_gb <= avail * 0.95:
        return "🟢", "fits on GPU"
    if need_gb <= avail * 1.6:
        return "🟡", "partial — lower GPU layers or context; slower"
    return "🔴", "too big for this GPU"


Q4_K_M_BITS = 4.85         # average bits per weight of a Q4_K_M file
VISION_PROJECTOR_GB = 0.85  # typical mmproj size


def estimate_q4_bytes(params, vision=False):
    """Approximate size of a model's Q4_K_M file (plus projector) from its parameters."""
    return params * Q4_K_M_BITS / 8 + (VISION_PROJECTOR_GB * GIB if vision else 0)


def fit_short(need_gb, gpu):
    emoji, _ = fit_badge(need_gb, gpu)
    return f"{emoji} " + {"🟢": "fits", "🟡": "partial", "🔴": "too big"}.get(emoji, "unknown")


def gpu_summary(gpu):
    if gpu is None:
        return "No NVIDIA GPU detected — models will run on CPU (or Apple Silicon via llama.cpp)."
    return (f"**GPU:** {gpu.name} · {gpu.total_gb:.1f} GB VRAM · "
            f"{gpu.free_gb:.1f} GB free at startup")
