"""Headless mode: no browser window. Load the models named in opstudio.ini and serve
their OpenAI-compatible APIs on this computer until stopped (Ctrl+C, or
stop-opStudio.bat): llama-server's chat API for [model], opStudio's images API
(imageapi.py, in front of sd-server) for [image]. With [ui] page = local or network it also serves the opStudio
page, so a browser (on another computer, for network, behind a login) can use it.

    python -m opstudio --headless [--config path\\to\\opstudio.ini] [--api-port 8082]
"""
import atexit
import json
import socket
import sys
import time
from pathlib import Path

from . import catalog, config, hardware, imagegen, imagekits, modelinfo, paths, tls
from . import progress as progress_mod
from .engine import Engine, ServerBackend
from .gpuswap import GpuSwap
from .tray import Tray


class HeadlessError(Exception):
    """Something the person can fix; printed without a traceback."""


class IsImageModel(HeadlessError):
    """[model] names an image model: headless serves it as the image model instead."""


def say(text=""):
    print(text, flush=True)


def _port_in_use(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _local_hits(name, root=None):
    """Downloaded models whose file name is `name` (case-insensitive)."""
    root = root or paths.MODELS
    if not root.exists():
        return []
    want = name.lower()
    return sorted(p for p in root.rglob("*.gguf")
                  if p.name.lower() == want and ".cache" not in p.parts)


NOT_SERVED = ("{what} is {kind} model: headless mode serves chat models (under [model] "
              "in opstudio.ini) and image models (under [image]), not this kind. {where}")
VIDEO_HOME = "It's downloaded in {folder}: use it on the Video tab."


def _image_copy(repo):
    """Where `repo` is downloaded among the image/video models, or None."""
    root = paths.IMAGE_MODELS
    if not root.exists():
        return None
    name = repo.replace("/", "__").lower()
    for p in root.rglob("*"):
        if p.is_dir() and p.name.lower() == name and ".cache" not in p.parts:
            return p
    for meta in root.rglob(catalog.META_FILE):     # video kits: folder named by kit
        try:
            saved = json.loads(meta.read_text(encoding="utf-8")).get("repo") or ""
        except (OSError, ValueError, AttributeError):
            continue
        if saved.lower() == repo.lower():
            return meta.parent
    return None


def _repo_files(folder):
    """The model files to choose from in a downloaded repo folder (subfolders too:
    some repos keep each quantization in its own folder), first shard only."""
    if not folder.exists():
        return []
    local = sorted(p for p in folder.rglob("*.gguf")
                   if ".cache" not in p.parts and not catalog.is_projector(p.name))
    return [p for p in local
            if not catalog.SHARD_RE.search(p.name)
            or catalog.SHARD_RE.search(p.name).group(1) == "00001"]


def _network_addresses():
    """This computer's addresses on the local network (best effort, nothing is sent)."""
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))            # picks the outgoing interface only
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        host = socket.gethostname()
        found += [a for a in socket.gethostbyname_ex(host)[2] if a not in found]
    except OSError:
        pass
    return [a for a in found if not a.startswith("127.")]


def _serve_page(engine, settings, served=None, images=None, image_model=None, tray=None):
    """Serve the opStudio page (models already loaded) until Ctrl+C or Quit. served: the
    HTTPS certificate (tls.Served), or None for plain http. images: the image engine the
    images API uses too (one sd-server, one picture at a time); image_model: the path
    the Image tab starts on."""
    from . import __main__ as launcher      # running.json, so a later start finds us
    from .app import build_app
    if images is None:
        images = imagegen.ImageEngine()
        atexit.register(images.stop)
        if tray is not None:
            tray.images = images
    if settings.unload_chat and images.swap is None:
        images.swap = GpuSwap(engine, images)
        atexit.register(images.swap.close)
    demo = build_app(engine, images, image_model=image_model)
    auth = (settings.username, settings.password) if settings.password else None
    launcher._write_running(settings.ui_port)
    atexit.register(launcher._clear_running)
    demo.queue().launch(server_name=settings.page_host, server_port=settings.ui_port,
                        auth=auth, auth_message="opStudio: sign in with the username and "
                                                "password from opstudio.ini.",
                        prevent_thread_lock=True, quiet=True,
                        allowed_paths=[str(paths.CHATS), str(paths.IMAGES),
                                       str(paths.VIDEOS)],
                        **(served.launch_args() if served else {}))
    scheme = "https" if served else "http"
    say(f"   The opStudio page: {scheme}://127.0.0.1:{settings.ui_port}  (this computer)")
    if settings.page == "network":
        addrs = _network_addresses()
        for addr in addrs:
            say(f"                      {scheme}://{addr}:{settings.ui_port}  (other "
                "computers on this network)")
        if not addrs:
            say(f"                      {scheme}://<this computer's address>:"
                f"{settings.ui_port}  (other computers: run ipconfig for the IPv4 Address)")
    for line in (served.notes() if served else []):
        say(f"   {line}")
    if settings.page == "network" and not served:
        say("   ⚠️ https = no: the page and your password travel unencrypted on the network.")
    if settings.page == "network":
        say(f"   Sign in as “{settings.username}” with the password from opstudio.ini. "
            "Windows may ask to allow Python through the firewall: allow it on private "
            "networks.")
    say("   Press Ctrl+C to stop (or Quit on the page, or run stop-opStudio.bat).")
    demo.block_thread()                      # until Ctrl+C (Quit exits the process)
    return 0


def _plain(markdown):
    return markdown.replace("**", "").replace("`", "").replace("\n\n", "  ")


def _download(repo, settings):
    """Download the repo's chosen (or best) file. Returns the local model path."""
    say(f"⬇ {repo} isn't downloaded yet: looking at its files on Hugging Face…")
    try:
        variants, projectors, meta = catalog.repo_details(repo)
    except Exception as e:
        raise HeadlessError(f"Couldn't list the files of {repo} on Hugging Face: {e}") from e
    if not variants:
        raise HeadlessError(f"{repo} has no GGUF model files.")
    kind = (meta or {}).get("type", "text")
    if kind in IMAGE_TYPES:
        raise IsImageModel(repo)
    if not modelinfo.TYPES.get(kind, modelinfo.TYPES["other"])[1]:
        label = modelinfo.type_label(kind).lower()
        article = "an" if label[0] in "aeiou" else "a"
        raise HeadlessError(NOT_SERVED.format(what=repo, kind=f"{article} {label}", where=""))
    proj = projectors[0] if (projectors and settings.vision) else None
    if settings.file:
        want = settings.file.lower()
        pick = next((v for v in variants
                     if want in [v.key.lower()] + [f.lower() for f in v.files]), None)
        if pick is None:
            raise HeadlessError(f"{repo} has no file called {settings.file}. It has: "
                                + ", ".join(v.key for v in variants))
    else:
        pick = catalog.best_variant(variants, proj[1] if proj else 0, settings.context,
                                    hardware.detect_gpu())
        say(f"  opStudio picked {pick.key} ({pick.quant}), the best file for this GPU. "
            "Set “file” in opstudio.ini to choose another.")
    total = pick.size + (proj[1] if proj else 0)
    prog = progress_mod.Progress(total, len(pick.files) + bool(proj))
    work = lambda: catalog.download(repo, pick.files, proj[0] if proj else None, meta,
                                    progress=prog)
    gen = progress_mod.watch(work, prog, every=2.0)
    while True:
        try:
            say("  " + _plain(next(gen)))
        except StopIteration as stop:
            path = stop.value
            break
    say(f"✅ Downloaded to {path}")
    return Path(path)


IMAGE_TYPES = ("image-gen", "image-edit")


def _inside(p, root):
    try:
        Path(p).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, OSError):
        return False


def _image_hits(name):
    """Downloaded image/video model files called `name` (case-insensitive)."""
    root = paths.IMAGE_MODELS
    if not root.exists():
        return []
    want = name.lower()
    return sorted(p for p in root.rglob("*")
                  if p.name.lower() == want and p.suffix.lower() in imagegen.MODEL_EXTS
                  and ".cache" not in p.parts)


def _not_chat(what, folder):
    """[model] names a downloaded image or video model: an image model is served as
    the image model (IsImageModel); a video model can't be served headless."""
    folder = Path(folder)
    if folder.name.startswith("video__"):
        raise HeadlessError(NOT_SERVED.format(what=what, kind="a video",
                                              where=VIDEO_HOME.format(folder=folder)))
    raise IsImageModel(what)


def _say_progress(work, prog, title="Downloading"):
    """Run work() in the background, printing its progress every 2 s; its result."""
    gen = progress_mod.watch(work, prog, title, every=2.0)
    while True:
        try:
            say("  " + _plain(next(gen)))
        except StopIteration as stop:
            return stop.value


def _image_files(folder):
    """Image model files opStudio can run in a downloaded repo folder."""
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*")
                  if p.suffix.lower() in imagegen.MODEL_EXTS and ".cache" not in p.parts
                  and imagegen.kit_of(p) is not None)


def _download_image(repo, file):
    say(f"⬇ {repo} isn't downloaded yet: looking at its files on Hugging Face…")
    try:
        variants, _, meta = catalog.repo_details(repo)
    except Exception as e:
        raise HeadlessError(f"Couldn't list the files of {repo} on Hugging Face: {e}") from e
    if meta.get("type") not in IMAGE_TYPES:
        raise HeadlessError(f"{repo} isn't an image model (Hugging Face lists it as "
                            f"“{modelinfo.type_label(meta.get('type'))}”). Put an image "
                            "model under [image] in opstudio.ini, or a chat model under "
                            "[model].")
    kit = imagekits.kit_for(meta.get("repo") or repo, meta.get("base"))
    if kit is None:
        raise HeadlessError(f"opStudio can't run {repo} yet. Image models it can run: "
                            + imagekits.supported_names() + ".")
    if not variants:
        raise HeadlessError(f"{repo} has no GGUF model files.")
    if file:
        want = file.lower()
        pick = next((v for v in variants
                     if want in [v.key.lower()] + [f.lower() for f in v.files]), None)
        if pick is None:
            raise HeadlessError(f"{repo} has no file called {file}. It has: "
                                + ", ".join(v.key for v in variants))
    else:
        pick = catalog.best_variant(variants, 0, 0, hardware.detect_gpu())
        say(f"  opStudio picked {pick.key} ({pick.quant}), the best file for this GPU. "
            "Set “file” under [image] in opstudio.ini to choose another.")
    parts = imagegen.missing_parts(kit)
    if parts:
        say("  It also needs: " + ", ".join(f"{p.label} ({p.gb:.1f} GB)" for p in parts))
    total = pick.size + sum(int(p.gb * 1e9) for p in parts)
    prog = progress_mod.Progress(total, len(pick.files) + len(parts))
    path = _say_progress(lambda: imagegen.download_model(repo, pick.files, kit, meta,
                                                         progress=prog), prog)
    say(f"✅ Downloaded to {path}")
    return Path(path)


def resolve_image_model(name, file="", download=True):
    """(path, kit) of the image model to serve: a path inside image-models, a
    downloaded file's name, or a Hugging Face repo (downloaded if needed, unless
    download=False). Downloads any parts it still needs, too."""
    p = Path(name).expanduser()
    if p.suffix.lower() in imagegen.MODEL_EXTS and (p.is_absolute() or p.parent != Path(".")):
        if not p.exists():
            raise HeadlessError(f"There's no image model file at {p}.")
        if not _inside(p, paths.IMAGE_MODELS):
            raise HeadlessError(f"{p} must be inside opStudio's image-models folder "
                                f"({paths.IMAGE_MODELS}), where the image engine looks.")
        path = p.resolve()
    elif p.suffix.lower() in imagegen.MODEL_EXTS:
        hits = [h for h in _image_hits(name) if not h.parent.name.startswith("video__")]
        if not hits:
            raise HeadlessError(f"No downloaded image model is called {name}. Download it "
                                "on the Discover tab (🎨 rows), or put its Hugging Face "
                                "repo under [image] to download it here.")
        if len(hits) > 1:
            say(f"  Several downloads are called {name}; using {hits[0]}")
        path = hits[0].resolve()
    elif "/" in name:
        repo = name.strip("/")
        local = _image_files(imagegen.repo_dir(repo))
        if file:
            local = [q for q in local if q.name.lower() == file.lower()]
        if len(local) > 1:
            raise HeadlessError(f"{repo} has several downloaded files: "
                                + ", ".join(q.name for q in local)
                                + ". Name one under “file” in [image] in opstudio.ini.")
        if local:
            path = local[0].resolve()
        elif not download:
            raise HeadlessError(f"{repo} isn't downloaded yet. Download it on the Discover "
                                "tab (or start headless.bat once, which downloads it).")
        else:
            path = _download_image(repo, file).resolve()
    else:
        raise HeadlessError(f"“{name}” isn't an image model file name, a path, or a "
                            "Hugging Face repo (owner/name).")
    kit = imagegen.kit_of(path)
    if kit is None:
        raise HeadlessError(f"opStudio can't run {path.name} as an image model. Image "
                            "models it can run: " + imagekits.supported_names() + ".")
    parts = imagegen.missing_parts(kit)
    if parts and download:
        say(f"⬇ {kit.name} still needs: " + ", ".join(p.label for p in parts))
        prog = progress_mod.Progress(sum(int(p.gb * 1e9) for p in parts), len(parts))

        def fetch_all():
            for part in parts:
                imagegen.download_part(part, prog)
        _say_progress(fetch_all, prog)
    elif parts:
        raise HeadlessError(f"{kit.name} still needs parts that aren't downloaded: "
                            + ", ".join(p.label for p in parts))
    return path, kit


def _ensure_image_engine():
    """Set up stable-diffusion.cpp once, as the Image tab's setup button does."""
    from . import fetch_sd
    if fetch_sd.find_sd_server() is not None:
        return
    say("⬇ Setting up the image engine (stable-diffusion.cpp, from GitHub)…")
    prog = progress_mod.Progress()
    try:
        _say_progress(lambda: fetch_sd.install(prog.set), prog,
                      "Downloading stable-diffusion.cpp")
    except Exception as e:
        raise HeadlessError(f"Setting up the image engine failed: {e}") from e
    say("✅ Image engine set up.")


def resolve_model(settings, download=True):
    """The local .gguf to load for settings.model: a path, a downloaded file's name,
    or a Hugging Face repo id (downloaded if needed, unless download=False)."""
    m = settings.model
    p = Path(m).expanduser()
    if p.suffix.lower() in imagegen.MODEL_EXTS and (p.is_absolute() or p.parent != Path(".")):
        if not p.exists():
            raise HeadlessError(f"There's no model file at {p}.")
        if _inside(p, paths.IMAGE_MODELS):
            _not_chat(m, p.parent)
        return p.resolve()
    if p.suffix.lower() in imagegen.MODEL_EXTS:
        hits = _local_hits(m)
        if not hits and _image_hits(m):
            _not_chat(m, _image_hits(m)[0].parent)
        if not hits:
            raise HeadlessError(f"No downloaded model is called {m}. Download it on the "
                                "Discover tab, or put its Hugging Face repo in “model” "
                                "(e.g. unsloth/Qwen3-8B-GGUF) to download it here.")
        if len(hits) > 1:
            say(f"  Several downloads are called {m}; using {hits[0]}")
        return hits[0].resolve()
    if "/" in m:
        repo = m.strip("/")
        local = _repo_files(catalog.repo_dir(repo))
        if not local:
            image = _image_copy(repo)
            if image is not None:
                _not_chat(repo, image)
        if settings.file:
            local = [p for p in local if p.name.lower() == settings.file.lower()]
        if len(local) == 1:
            return local[0].resolve()
        if len(local) > 1:
            raise HeadlessError(f"{repo} has several downloaded files: "
                                + ", ".join(p.name for p in local)
                                + ". Name one under “file” in opstudio.ini.")
        if not download:
            raise HeadlessError(f"{repo} isn't downloaded yet. Download it on the Discover "
                                "tab (or start headless.bat once, which downloads it).")
        return _download(repo, settings).resolve()
    raise HeadlessError(f"“{m}” isn't a model file name (ending in .gguf), a path, or a "
                        "Hugging Face repo (like unsloth/Qwen3-8B-GGUF).")


def _check_ports(settings, serve_chat, serve_images):
    used = []
    if serve_chat:
        used.append((settings.api_port, "api_port under [server]"))
    if serve_images:
        used.append((settings.image_api_port, "api_port under [image]"))
    if settings.page != "off":
        used.append((settings.ui_port, "port under [ui]"))
    seen = {}
    for port, what in used:
        if port in seen:
            raise HeadlessError(f"{seen[port]} and {what} are both {port} in opstudio.ini: "
                                "give them different numbers.")
        seen[port] = what
    if serve_images:
        engine_port = imagegen.ImageEngine().port
        if _port_in_use(engine_port):
            raise HeadlessError(
                f"The image engine's port {engine_port} is already in use (opStudio may "
                "already be running, with its image engine). Stop it first "
                "(stop-opStudio.bat).")
    for port, what in used:
        if _port_in_use(port):
            raise HeadlessError(
                f"Port {port} is already in use (opStudio may already be running). Stop "
                f"it first (stop-opStudio.bat), or set another {what} in opstudio.ini.")


def run(config_path=None, backend="auto", api_port=None, notify=None, tray=None):
    """Returns the process exit code. notify(kind, text), when given (headless in the
    background, with no window): kind "created" (opstudio.ini was just made), "error"
    (couldn't start, or stopped unexpectedly) or "ready" (serving; text says where).
    tray: the tray.Tray to keep up to date, if any."""
    background = notify is not None         # no window: Ctrl+C isn't an option
    notify = notify or (lambda kind, text: None)
    tray = tray or Tray()                   # not started: does nothing
    path = Path(config_path) if config_path else config.CONFIG
    engine = images = image_api = None
    model = image_path = None
    try:
        if config.ensure(path):
            say(f"Created {path}.")
            say("Open it in a text editor, put the model to load after “model =” (a chat "
                "model under [model], an image model under [image], or both), save it, "
                "and start headless mode again.")
            notify("created", f"Created {path}.\n\nOpen it in Notepad, put the model to "
                              "load after “model =” (a chat model under [model], an image "
                              "model under [image], or both), save it, and start headless "
                              "mode again.")
            return 2
        settings = config.load(path)
        if api_port:
            settings.api_port = api_port
        say(f"opStudio headless · settings from {path}")
        tray.status("getting the models ready (downloading any that are missing)")
        image_name, image_file = settings.image_model, settings.image_file
        if settings.model:
            try:
                model = resolve_model(settings)
            except IsImageModel:
                if image_name:
                    raise HeadlessError(
                        f"“{settings.model}” under [model] is an image model, and [image] "
                        f"names one too ({image_name}). Put a chat model under [model], "
                        "or leave it empty to serve only the image model.") from None
                say(f"  {settings.model} is an image model: serving it on the images API.")
                image_name, image_file = settings.model, settings.file
        _check_ports(settings, model is not None, bool(image_name))
        served = None
        if settings.page != "off" and settings.use_https:
            try:
                served = tls.prepare(settings.cert_file, settings.key_file)
            except tls.TLSError as e:
                raise HeadlessError(str(e)) from e
        if image_name:
            image_path, kit = resolve_image_model(image_name, image_file)
            _ensure_image_engine()
        engine = tray.engine = Engine(backend, settings.api_port)
        if model is not None:
            if engine.backend is None:
                raise HeadlessError(engine.problem)
            if not isinstance(engine.backend, ServerBackend):
                raise HeadlessError("Headless mode needs llama.cpp's llama-server (it serves "
                                    "the API); run setup.bat, and don't use --backend python.")
            projector = catalog.find_projector(model) if settings.vision else None
            layers = "all" if settings.gpu_layers < 0 else settings.gpu_layers
            say(f"⏳ Loading {model.name} · context {settings.context} · GPU layers: {layers}"
                + (" · with its vision projector" if projector else "") + "…")
            tray.status(f"loading {model.name}")
            try:
                engine.load(str(model), settings.context, settings.gpu_layers, projector)
            except Exception as e:
                raise HeadlessError(f"Couldn't load {model.name}:\n{e}") from e
        if image_path is not None:
            from .imageapi import ImageAPI
            images = tray.images = imagegen.ImageEngine()
            atexit.register(images.stop)
            if settings.unload_chat:
                images.swap = GpuSwap(engine, images)
            tray.status("starting the image engine")
            say(f"⏳ Starting the image engine for {image_path.name}…")
            try:
                images.start()
            except RuntimeError as e:
                raise HeadlessError(f"The image engine didn't start:\n{e}") from e
            image_api = ImageAPI(images, image_path, kit, settings.image_api_port)
            image_api.start()
    except (config.ConfigError, HeadlessError) as e:
        say(f"❌ {e}")
        tray.failed("couldn't start")
        notify("error", str(e))
        if engine is not None and getattr(engine, "loaded", False):
            engine.unload()
        if images is not None:
            images.stop()
        return 1

    say("")
    if model is not None:
        url = engine.backend.api_url
        say(f"✅ Serving {model.name}")
        say(f"   OpenAI-compatible chat API: {url}  (this computer only; any model name "
            "works)")
        say(f"   e.g. curl {url}/chat/completions -H \"Content-Type: application/json\" "
            "-d \"{\\\"messages\\\":[{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"Hi\\\"}]}\"")
    if image_api is not None:
        say(f"✅ Serving {image_path.name} ({kit.name})")
        say(f"   OpenAI-compatible images API: {image_api.url}  (this computer only)")
        say(f"   e.g. curl {image_api.url}/images/generations -H \"Content-Type: "
            "application/json\" -d \"{\\\"prompt\\\":\\\"a red fox in the snow\\\","
            "\\\"size\\\":\\\"1024x1024\\\"}\"")
        say(f"   Pictures are also saved in {paths.IMAGES}")
        if model is not None and settings.unload_chat:
            say("   unload_chat = yes: the chat API is away while a picture is made, then "
                "comes back by itself")
    ready = []
    links = {"chat": engine.backend.api_url if model is not None else None,
             "pictures": image_api.url if image_api is not None else None}
    if model is not None:
        ready.append(f"Chat: {model.name}\n   {engine.backend.api_url}")
    if image_api is not None:
        ready.append(f"Images: {image_path.name}\n   {image_api.url}")
    if settings.page != "off":
        scheme = "https" if served else "http"
        page = f"The opStudio page: {scheme}://127.0.0.1:{settings.ui_port}  (this computer)"
        if settings.page == "network":
            addrs = _network_addresses()
            page += "".join(f"\n   {scheme}://{a}:{settings.ui_port}  (other computers)"
                            for a in addrs)
            if addrs:
                links["network"] = f"{scheme}://{addrs[0]}:{settings.ui_port}"
        ready.append(page)
        links["page"] = f"{scheme}://127.0.0.1:{settings.ui_port}/?__theme=dark"
    tray.ready(**links)
    notify("ready", "\n\n".join(ready))
    try:
        if settings.page != "off":
            return _serve_page(engine, settings, served, images,
                               str(image_path) if image_path else None, tray)
        say("   Running in the background: stop it from its icon near the clock, or with "
            "stop-opStudio.bat." if background
            else "   Press Ctrl+C to stop (or run stop-opStudio.bat).")
        while True:
            time.sleep(1)
            proc = getattr(engine.backend, "proc", None)
            making = images is not None and images.swap and images.swap.users
            if (proc is not None and proc.poll() is not None and engine.loaded
                    and engine.backend.proc is proc and not making):
                say("❌ llama-server stopped unexpectedly. The end of its log:")
                tail = engine.backend._tail_log(20)
                say(tail)
                tray.failed("the chat model stopped unexpectedly")
                notify("error", "llama-server stopped unexpectedly. The end of its log:\n\n"
                       + "\n".join(tail.splitlines()[-8:]))
                return 1
    except KeyboardInterrupt:
        say("\n⏹ Stopping…")
        return 0
    finally:
        if images is not None and images.swap:
            images.swap.close()
        if image_api is not None:
            image_api.stop()
        if images is not None:
            images.stop()
        engine.unload()
        say("Stopped.")


if __name__ == "__main__":
    sys.exit(run())
