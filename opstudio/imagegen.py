"""Image generation with stable-diffusion.cpp's sd-server.

opStudio starts sd-server the first time you generate, pointing it at
image-models/. Each request names the kit's built-in recipe and the files for
its slots; sd-server loads them (keeping idle parts in system RAM with
--offload-to-cpu, so big models fit a 10 GB GPU), samples, and reports
progress and a live preview through its job API.
"""
import base64
import io
import json
import os
import random
import subprocess
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import httpx

from . import fetch_sd, imagekits, jobs, paths, winjob
from . import progress as progress_mod
from .hardware import GIB, no_window

DIFFUSION = "diffusion_models"
MODEL_EXTS = (".gguf", ".safetensors", ".sft")
META_FILE = "opstudio-meta.json"
IDLE_RELEASE_S = 600        # sd-server frees cached weights after 10 idle minutes


# ---------- the local library ----------

def repo_dir(repo_id):
    return paths.IMAGE_MODELS / DIFFUSION / repo_id.replace("/", "__")


def part_path(part):
    return paths.IMAGE_MODELS / part.local


def missing_parts(kit):
    """Everything this family still needs downloaded, editing parts included."""
    return [p for p in kit.all_parts if not part_path(p).exists()]


def missing_for(kit, editing=False):
    """What one job needs that isn't here: painting needs kit.parts, editing by
    instruction also kit.edit_parts."""
    need = kit.all_parts if editing else kit.parts
    return [p for p in need if not part_path(p).exists()]


def missing_gb(kit):
    return sum(p.gb for p in missing_parts(kit))


def installed_models():
    """[(label, path)] for downloaded image models opStudio can run."""
    root = paths.IMAGE_MODELS / DIFFUSION
    out = []
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in MODEL_EXTS or ".cache" in p.parts:
            continue
        kit = kit_of(p)
        if kit is None:
            continue
        size = p.stat().st_size / GIB
        need = " · ⚠️ parts missing" if missing_for(kit) else ""
        out.append((f"{kit.name} · {p.name} ({size:.1f} GB){need}", str(p.resolve())))
    return out


def kit_of(model_path):
    """The kit for a downloaded file: from its saved info, else its names."""
    p = Path(model_path)
    try:
        meta = json.loads((p.parent / META_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    return imagekits.kit_for(meta.get("repo"), meta.get("base"), p.name)


def download_model(repo_id, files, kit, meta=None, progress=None):
    """Download a diffusion model plus any companion parts not already here.

    Returns the path of the model file. `progress` (a progress.Progress) counts bytes."""
    from huggingface_hub import hf_hub_download     # imported here: optional for tests
    dest = repo_dir(repo_id)
    dest.mkdir(parents=True, exist_ok=True)
    if meta:
        (dest / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for f in files:
        progress_mod.fetch(hf_hub_download, repo_id, f, dest, progress)
    for part in missing_parts(kit):          # editing parts too, so editing just works
        download_part(part, progress)
    return str((dest / sorted(files)[0]).resolve())


def download_part(part, progress=None):
    """Fetch one companion file into image-models/<category>/."""
    from huggingface_hub import hf_hub_download
    folder = paths.IMAGE_MODELS / part.category
    folder.mkdir(parents=True, exist_ok=True)
    got = Path(progress_mod.fetch(hf_hub_download, part.repo, part.file, folder / ".staging",
                                  progress))
    final = part_path(part)
    os.replace(got, final)          # repo subfolders (vae/, split_files/) flattened


# ---------- the engine ----------

class ImageEngine:
    def __init__(self, port=8091):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.proc = None
        self._log = None
        self._lock = threading.Lock()
        self.job_id = None
        self.installing = False
        self.work = jobs.Slot()     # the picture or video being made from the page
        self.swap = None        # a gpuswap.GpuSwap: unload the chat model meanwhile

    def gpu(self):
        """Wrap the making of a picture or video in this (see gpuswap)."""
        return self.swap.turn() if self.swap else nullcontext()

    @property
    def installed(self):
        return fetch_sd.find_sd_server() is not None

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def describe(self):
        exe = fetch_sd.find_sd_server()
        if exe is None:
            return ("**Image engine:** not set up yet. It's stable-diffusion.cpp, downloaded "
                    "once into opStudio's `bin` folder.")
        ver = fetch_sd.installed_version()
        state = "running" if self.running else "starts when you generate"
        return f"**Image engine:** stable-diffusion.cpp{f' {ver}' if ver else ''} · {state}"

    def _tail_log(self, n=25):
        try:
            lines = (paths.LOGS / "sd-server.log").read_text(
                encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-n:])
        except OSError:
            return ""

    def start(self):
        """Start sd-server if needed and wait until it answers."""
        with self._lock:
            if self.running:
                return
            exe = fetch_sd.find_sd_server()
            if exe is None:
                raise RuntimeError("The image engine isn't set up yet: press "
                                   "“Set up image generation” first.")
            paths.LOGS.mkdir(parents=True, exist_ok=True)
            paths.IMAGE_MODELS.mkdir(parents=True, exist_ok=True)
            self._log = open(paths.LOGS / "sd-server.log", "w",
                             encoding="utf-8", errors="replace")
            cmd = [str(exe), "--model-dir", str(paths.IMAGE_MODELS),
                   "--listen-ip", "127.0.0.1", "--listen-port", str(self.port),
                   "--offload-to-cpu", "--weight-residency-ttl", str(IDLE_RELEASE_S)]
            self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                         cwd=str(exe.parent), **no_window())
            winjob.adopt(self.proc)    # Windows: stops with opStudio, however it ends
            deadline = time.time() + 120
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    tail = self._tail_log()
                    self._stop_locked()
                    raise RuntimeError(f"The image engine stopped while starting.\n\n{tail}")
                try:
                    if httpx.get(f"{self.base}/sdcpp/v1/recipes", timeout=2).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            self._stop_locked()
            raise RuntimeError("Timed out waiting for the image engine to start.")

    def _stop_locked(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
            self.proc = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def stop(self):
        """Stop sd-server, freeing all its memory."""
        with self._lock:
            self._stop_locked()

    def _file_ids(self):
        """{absolute path: sd-server file id} after a rescan of image-models/."""
        httpx.post(f"{self.base}/sdcpp/v1/models/refresh", timeout=30)
        r = httpx.get(f"{self.base}/sdcpp/v1/model-files", timeout=30)
        r.raise_for_status()
        out = {}
        for f in r.json().get("files", []):
            try:
                out[str(Path(f["path"]).resolve())] = f["id"]
            except (KeyError, OSError):
                continue
        return out

    def generate(self, model_path, prompt, negative="", width=1024, height=1024,
                 steps=20, cfg=1.0, seed=-1, picture=None, mode="rework", strength=0.6,
                 more_pictures=()):
        """Paint one image. Yields progress dicts; the last one has "image" (a file path).

        With `picture` (PNG bytes): mode "rework" repaints it guided by the prompt
        (image-to-image; `strength` 0..1 is how much changes), mode "edit" changes it
        as the prompt instructs (families with kit.edit). In edit mode,
        `more_pictures` (PNG bytes each) are sent after it, so the instruction can
        combine them ("put the cat from picture 1 on the sofa in picture 2").

        {"stage", "detail", "completed", "total", "elapsed_s", "preview" (PNG bytes
        or None), "seed"} while working, then {"done": True, "image", "seed",
        "elapsed_s"}. Raises RuntimeError on failure.
        """
        kit = kit_of(model_path)
        if kit is None:
            raise RuntimeError("opStudio doesn't know how to run this image model.")
        editing = bool(picture) and mode == "edit"
        if editing and not kit.edit:
            raise RuntimeError(f"{kit.name} can't edit by instruction; choose “Rework "
                               f"it” instead, or a model that edits: "
                               f"{imagekits.editing_names()}.")
        missing = missing_for(kit, editing)
        if missing:
            raise RuntimeError("Some parts this model needs aren't downloaded yet: "
                               + ", ".join(p.label for p in missing)
                               + ". Press “Download missing parts”.")
        with self.gpu():
            self.start()
            ids = self._file_ids()

            def file_id(path):
                fid = ids.get(str(Path(path).resolve()))
                if fid is None:
                    raise RuntimeError(f"The image engine can't see {Path(path).name}. "
                                       "It must be inside opStudio's image-models folder.")
                return fid
            models = {"diffusion_model": file_id(model_path)}
            for part in (kit.all_parts if editing else kit.parts):
                models[part.slot] = file_id(part_path(part))
            seed = int(seed)
            if seed < 0:
                seed = random.randint(0, 2 ** 31 - 1)    # chosen here so it can be shown
            body = {"prompt": prompt, "negative_prompt": negative or "",
                    "width": int(width), "height": int(height), "seed": seed,
                    "batch_count": 1, "preview": "proj", "preview_interval": 1,
                    "output_format": "png",
                    "sample_params": {"guidance": {"txt_cfg": float(cfg)}},
                    "model": {"recipe": kit.recipe, "models": models}}
            if kit.guidance is not None:
                body["sample_params"]["guidance"]["distilled_guidance"] = float(kit.guidance)
            if not kit.fixed_steps:
                body["sample_params"]["sample_steps"] = int(steps)
            if picture:
                b64 = base64.b64encode(picture).decode("ascii")
                if editing:
                    body["ref_images"] = [b64] + [   # the picture(s) to change, as instructed
                        base64.b64encode(p).decode("ascii") for p in more_pictures if p]
                else:
                    body["init_image"] = b64          # the picture to repaint
                    body["strength"] = max(0.0, min(1.0, float(strength)))
            r = httpx.post(f"{self.base}/sdcpp/v1/img_gen", json=body, timeout=30)
            if r.status_code != 202:
                raise RuntimeError(f"The image engine refused the request "
                                   f"({r.status_code}): {_error_text(r)}")
            self.job_id = r.json()["id"]
            started = time.time()
            try:
                while True:
                    time.sleep(0.5)
                    job = httpx.get(f"{self.base}/sdcpp/v1/jobs/{self.job_id}", timeout=30).json()
                    status = job.get("status")
                    if status == "completed":
                        images = (job.get("result") or {}).get("images") or []
                        if not images:
                            raise RuntimeError("The image engine finished without an image.")
                        out = save_image(base64.b64decode(images[0]["b64_json"]), seed)
                        yield {"done": True, "image": out, "seed": seed,
                               "elapsed_s": time.time() - started}
                        return
                    if status in ("failed", "cancelled"):
                        err = job.get("error") or {}
                        if status == "cancelled":
                            raise RuntimeError("Stopped.")
                        raise RuntimeError((err.get("message") or "Generation failed.")
                                           + f"\n\n{self._tail_log(15)}")
                    prog = job.get("progress") or {}
                    prev = job.get("preview") or {}
                    yield {"stage": prog.get("stage") or status or "queued",
                           "detail": prog.get("detail") or "",
                           "completed": prog.get("completed"), "total": prog.get("total"),
                           "elapsed_s": time.time() - started, "seed": seed,
                           "preview": base64.b64decode(prev["b64_json"])
                           if prev.get("b64_json") else None}
            finally:
                self.job_id = None

    def cancel(self):
        job = self.job_id
        if job and self.running:
            try:
                httpx.post(f"{self.base}/sdcpp/v1/jobs/{job}/cancel", timeout=10)
            except httpx.HTTPError:
                pass


def _error_text(r):
    try:
        e = r.json()
        return e.get("error", {}).get("message") if isinstance(e.get("error"), dict) \
            else e.get("error") or r.text[:300]
    except ValueError:
        return r.text[:300]


def save_image(png_bytes, seed):
    """Save a generated PNG under images/; returns its path."""
    paths.IMAGES.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = paths.IMAGES / f"{stamp}-seed{seed}.png"
    n = 1
    while path.exists():
        n += 1
        path = paths.IMAGES / f"{stamp}-seed{seed}-{n}.png"
    path.write_bytes(png_bytes)
    return str(path)


def preview_image(png_bytes):
    """A preview frame as a PIL image for the UI (None if unreadable)."""
    try:
        from PIL import Image            # installed with Gradio
        return Image.open(io.BytesIO(png_bytes)).convert("RGB")
    except Exception:
        return None


STAGES = {
    "queued": "Waiting to start", "waiting": "Waiting for the engine",
    "preparing": "Loading the model", "conditioning": "Reading the prompt",
    "sampling": "Painting", "vae_decode": "Finishing the picture",
    "vae_encode": "Preparing", "encoding": "Saving", "generating": "Working",
}


def describe_progress(ev):
    """One friendly line for a progress event."""
    label = STAGES.get(ev.get("stage"), str(ev.get("stage") or "Working").replace("_", " "))
    done, total = ev.get("completed"), ev.get("total")
    step = f" · step {done} of {total}" if ev.get("stage") == "sampling" and total else ""
    return f"⏳ {label}{step} · {ev.get('elapsed_s', 0):.0f} s"
