"""Video generation with stable-diffusion.cpp's sd-server (the image engine).

Video uses the same sd-server as the Image tab: its /sdcpp/v1/vid_gen endpoint,
the same job API (progress, preview, cancel) and the same image-models/ folder.
Video models go in image-models/diffusion_models/video__<kit>/, which the Image
tab's model list ignores (it only lists image families it knows).
"""
import base64
import json
import os
import random
import shutil
import time
from pathlib import Path

import httpx

from . import imagegen, paths, videokits
from . import progress as progress_mod

VIDEOS = paths.VIDEOS
META = {"video": True}
EXT_FOR_MIME = {"video/webm": ".webm", "video/mp4": ".mp4", "image/webp": ".webp",
                "video/x-msvideo": ".avi"}
# Asked for in this order: browsers play webm and mp4 inline; webp and avi only
# if the engine was built without the others.
FORMATS = ("webm", "mp4", None)


MODEL_EXTS = (".gguf", ".safetensors")


# ---------- the local library ----------

def model_dir(kit):
    return paths.IMAGE_MODELS / imagegen.DIFFUSION / f"video__{kit.key}"


def _same_model(path, name):
    p = Path(path)
    return (p.is_file() and p.suffix.lower() in MODEL_EXTS
            and videokits.stem(p.name) == videokits.stem(name))


def model_path(kit):
    """The kit's model file: the newest one here in any quantization (the Discover
    tab may have fetched a different one than the Video tab's default), else where
    the default one goes."""
    folder = model_dir(kit)
    found = [p for p in folder.iterdir() if _same_model(p, kit.local_name)] \
        if folder.is_dir() else []
    if found:
        return max(found, key=lambda p: p.stat().st_mtime)
    return folder / kit.local_name


def part_file(part):
    """A companion's file: the expected one, else the same file in another
    quantization (e.g. umt5-xxl-encoder-Q8_0.gguf), else the expected path."""
    exact = imagegen.part_path(part)
    if exact.exists():
        return exact
    folder = paths.IMAGE_MODELS / part.category
    if folder.is_dir():
        for p in sorted(folder.iterdir()):
            if _same_model(p, part.file) and p.suffix.lower() == Path(part.file).suffix.lower():
                return p
    return exact


def is_downloaded(kit):
    return model_path(kit).exists()


def missing_parts(kit):
    return [p for p in kit.parts if not part_file(p).exists()]


def missing_gb(kit):
    return (0 if is_downloaded(kit) else kit.gb) + sum(p.gb for p in missing_parts(kit))


def ready(kit):
    return is_downloaded(kit) and not missing_parts(kit)


def choices():
    """[(label, kit key)] for the model dropdown: every kit, with what's missing."""
    out = []
    for kit in videokits.KITS:
        need = missing_gb(kit)
        state = "✅" if need == 0 else f"⬇ {need:.1f} GB to download"
        out.append((f"{kit.name} · {state}", kit.key))
    return out


def _write_meta(kit, repo=None):
    folder = model_dir(kit)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / imagegen.META_FILE).write_text(
        json.dumps(dict(META, repo=repo or kit.repo, kit=kit.key), indent=2),
        encoding="utf-8")


def download(kit, progress=None, repo=None, files=None):
    """Download the kit's model and any parts not already here. `repo` and `files`:
    a particular file chosen on the Discover tab (any uploader, any quantization),
    instead of the kit's default. Returns the model's path."""
    from huggingface_hub import hf_hub_download     # imported here: optional for tests
    if files or not is_downloaded(kit):
        repo, files = (repo or kit.repo), list(files or [kit.file])
        _write_meta(kit, repo)
        for f in files:
            got = Path(progress_mod.fetch(hf_hub_download, repo, f,
                                          model_dir(kit) / ".staging", progress))
            os.replace(got, model_dir(kit) / Path(f).name)   # repo subfolders flattened
    for part in missing_parts(kit):
        imagegen.download_part(part, progress)
    return str(model_path(kit))


def adopt():
    """Move video models and their parts that ended up among the chat models
    (models/, e.g. downloaded on the Discover tab before it knew video models) to
    where the Video tab and the engine use them. Returns the file names moved."""
    moved = []
    if not paths.MODELS.is_dir():
        return moved
    parts = {p.file: p for k in videokits.KITS for p in k.parts}.values()
    for f in sorted(paths.MODELS.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in MODEL_EXTS or ".cache" in f.parts:
            continue
        kit = videokits.for_file(f.name)
        if kit:
            dest = model_dir(kit) / f.name
        else:
            part = next((p for p in parts if _same_model(f, p.file)
                         and f.suffix.lower() == Path(p.file).suffix.lower()), None)
            if part is None:
                continue
            dest = paths.IMAGE_MODELS / part.category / f.name
        if dest.exists():
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(dest))       # a rename when on the same drive
        except OSError:
            continue                             # e.g. in use: try again next time
        if kit:
            rel = f.relative_to(paths.MODELS).parts
            _write_meta(kit, rel[0].replace("__", "/") if len(rel) > 1 else None)
        moved.append(f.name)
    return moved


def download_bytes(kit):
    """(bytes, file count) still to download, for the progress bar."""
    parts = missing_parts(kit)
    total = sum(int(p.gb * 1e9) for p in parts) + (0 if is_downloaded(kit) else int(kit.gb * 1e9))
    return total, len(parts) + (0 if is_downloaded(kit) else 1)


# ---------- sizes ----------

def align_frames(n):
    """Wan makes 4n+1 frames: round to the nearest such count (at least 5)."""
    n = max(5, int(n))
    return ((n - 1 + 2) // 4) * 4 + 1


def fit_size(kit, width, height):
    """The kit's pixel area, with the picture's shape, in steps of its multiple."""
    area = kit.width * kit.height
    scale = (area / (width * height)) ** 0.5
    m = kit.size_multiple
    fit = lambda v: int(max(m * 8, min(1280, round(v * scale / m) * m)))
    return fit(width), fit(height)


# ---------- generating ----------

def generate(images, kit, prompt, negative="", width=832, height=480, frames=33, fps=16,
             steps=20, cfg=6.0, flow_shift=3.0, seed=-1, picture=None):
    """Make one video with `images` (an imagegen.ImageEngine). Yields progress dicts
    like ImageEngine.generate; the last is {"done", "video" (path), "seed",
    "elapsed_s", "frames"}. `picture`: PNG bytes of a start frame. Raises RuntimeError."""
    if not is_downloaded(kit) or missing_parts(kit):
        raise RuntimeError(f"{kit.name} isn't fully downloaded yet: press its "
                           "“Download” button first.")
    if kit.picture == "required" and not picture:
        raise RuntimeError(f"{kit.name} animates a picture: add a start picture first.")
    if kit.picture == "none" and picture:
        raise RuntimeError(f"{kit.name} can't start from a picture: remove it, or "
                           "choose a model that can.")
    with images.gpu():
        images.start()
        ids = images._file_ids()

        def file_id(path):
            fid = ids.get(str(Path(path).resolve()))
            if fid is None:
                raise RuntimeError(f"The engine can't see {Path(path).name}. It must be inside "
                                   "opStudio's image-models folder.")
            return fid
        models = {"diffusion_model": file_id(model_path(kit))}
        for part in kit.parts:
            models[part.slot] = file_id(part_file(part))
        seed = int(seed)
        if seed < 0:
            seed = random.randint(0, 2 ** 31 - 1)
        body = {"prompt": prompt, "negative_prompt": negative or "",
                "width": int(width), "height": int(height), "seed": seed,
                "video_frames": align_frames(frames), "fps": int(fps),
                "preview": "proj", "preview_interval": 1,
                "sample_params": {"sample_steps": int(steps), "flow_shift": float(flow_shift),
                                  "guidance": {"txt_cfg": float(cfg)}},
                "model": {"recipe": kit.recipe, "models": models}}
        if picture:
            body["init_image"] = base64.b64encode(picture).decode("ascii")
        r = None
        for fmt in FORMATS:
            if fmt:
                body["output_format"] = fmt
            else:
                body.pop("output_format", None)
            r = httpx.post(f"{images.base}/sdcpp/v1/vid_gen", json=body, timeout=30)
            if r.status_code == 202:
                break
            text = imagegen._error_text(r) or ""
            if not (fmt and r.status_code in (400, 422) and "format" in text.lower()):
                break                    # a real error, not "this build can't write <fmt>"
        if r.status_code != 202:
            raise RuntimeError(f"The engine refused the request ({r.status_code}): "
                               f"{imagegen._error_text(r)}")
        images.job_id = r.json()["id"]
        started = time.time()
        try:
            while True:
                time.sleep(1.0)
                job = httpx.get(f"{images.base}/sdcpp/v1/jobs/{images.job_id}", timeout=30).json()
                status = job.get("status")
                if status == "completed":
                    result = job.get("result") or {}
                    video = _video_of(result)
                    if not video:
                        raise RuntimeError("The engine finished without a video.")
                    data, mime = video
                    out = save_video(data, mime, seed)
                    yield {"done": True, "video": out, "seed": seed,
                           "elapsed_s": time.time() - started,
                           "frames": result.get("frame_count")}
                    return
                if status in ("failed", "cancelled"):
                    if status == "cancelled":
                        raise RuntimeError("Stopped.")
                    err = job.get("error") or {}
                    raise RuntimeError((err.get("message") or "Generation failed.")
                                       + f"\n\n{images._tail_log(15)}")
                prog = job.get("progress") or {}
                prev = job.get("preview") or {}
                yield {"stage": prog.get("stage") or status or "queued",
                       "detail": prog.get("detail") or "",
                       "completed": prog.get("completed"), "total": prog.get("total"),
                       "elapsed_s": time.time() - started, "seed": seed,
                       "preview": base64.b64decode(prev["b64_json"])
                       if prev.get("b64_json") else None}
        finally:
            images.job_id = None


def _video_of(result):
    """(bytes, mime type) from a finished job's result, whichever shape it has."""
    for item in [result] + list(result.get("videos") or []) + list(result.get("images") or []):
        if isinstance(item, dict) and item.get("b64_json"):
            mime = item.get("mime_type") or result.get("mime_type") or ""
            if not mime and item.get("output_format"):
                mime = {"webm": "video/webm", "mp4": "video/mp4", "webp": "image/webp",
                        "avi": "video/x-msvideo"}.get(item["output_format"], "")
            return base64.b64decode(item["b64_json"]), mime
    return None


def save_video(data, mime, seed):
    """Save under videos/; returns the path."""
    VIDEOS.mkdir(parents=True, exist_ok=True)
    ext = EXT_FOR_MIME.get(mime, ".webm")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = VIDEOS / f"{stamp}-seed{seed}{ext}"
    n = 1
    while path.exists():
        n += 1
        path = VIDEOS / f"{stamp}-seed{seed}-{n}{ext}"
    path.write_bytes(data)
    return str(path)


STAGES = dict(imagegen.STAGES, sampling="Making the frames",
              vae_decode="Turning frames into video", encoding="Saving the video")


def describe_progress(ev):
    label = STAGES.get(ev.get("stage"), str(ev.get("stage") or "Working").replace("_", " "))
    done, total = ev.get("completed"), ev.get("total")
    step = f" · step {done} of {total}" if ev.get("stage") == "sampling" and total else ""
    return f"⏳ {label}{step} · {ev.get('elapsed_s', 0):.0f} s"
