"""Headless mode: no browser window. Load the model named in opstudio.ini and serve
llama-server's OpenAI-compatible API on this computer until stopped (Ctrl+C, or
stop-opStudio.bat). With [ui] page = local or network it also serves the opStudio
page, so a browser (on another computer, for network, behind a login) can use it.

    python -m opstudio --headless [--config path\\to\\opstudio.ini] [--api-port 8082]
"""
import atexit
import socket
import sys
import time
from pathlib import Path

from . import catalog, config, hardware, paths, tls
from . import progress as progress_mod
from .engine import Engine, ServerBackend


class HeadlessError(Exception):
    """Something the person can fix; printed without a traceback."""


def say(text=""):
    print(text, flush=True)


def _port_in_use(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _local_hits(name):
    """Downloaded models whose file name is `name` (case-insensitive)."""
    if not paths.MODELS.exists():
        return []
    want = name.lower()
    return sorted(p for p in paths.MODELS.rglob("*.gguf")
                  if p.name.lower() == want and ".cache" not in p.parts)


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


def _serve_page(engine, settings, served=None):
    """Serve the opStudio page (model already loaded) until Ctrl+C or Quit. served: the
    HTTPS certificate (tls.Served), or None for plain http."""
    from . import __main__ as launcher      # running.json, so a later start finds us
    from .app import build_app
    from .imagegen import ImageEngine
    images = ImageEngine()
    atexit.register(images.stop)
    demo = build_app(engine, images)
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
        for addr in _network_addresses():
            say(f"                      {scheme}://{addr}:{settings.ui_port}  (other "
                "computers on this network)")
    for line in (served.notes() if served else []):
        say(f"   {line}")
    if settings.page == "network" and not served:
        say("   ⚠️ https = no: the page and your password travel unencrypted on the network.")
    if settings.page == "network":
        say(f"   Sign in as “{settings.username}” with the password from opstudio.ini. "
            "Windows may ask to allow Python through the firewall: allow it on private "
            "networks.")
    say("   Press Ctrl+C to stop (or Quit on the page, or run stop-opStudio.bat).")
    try:
        demo.block_thread()                  # until Ctrl+C (Quit exits the process)
    finally:
        images.stop()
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


def resolve_model(settings, download=True):
    """The local .gguf to load for settings.model: a path, a downloaded file's name,
    or a Hugging Face repo id (downloaded if needed, unless download=False)."""
    m = settings.model
    p = Path(m).expanduser()
    if p.suffix.lower() == ".gguf" and (p.is_absolute() or p.parent != Path(".")):
        if not p.exists():
            raise HeadlessError(f"There's no model file at {p}.")
        return p.resolve()
    if m.lower().endswith(".gguf"):
        hits = _local_hits(m)
        if not hits:
            raise HeadlessError(f"No downloaded model is called {m}. Download it on the "
                                "Discover tab, or put its Hugging Face repo in “model” "
                                "(e.g. unsloth/Qwen3-8B-GGUF) to download it here.")
        if len(hits) > 1:
            say(f"  Several downloads are called {m}; using {hits[0]}")
        return hits[0].resolve()
    if "/" in m:
        repo = m.strip("/")
        folder = catalog.repo_dir(repo)
        local = sorted(p for p in folder.glob("*.gguf") if not catalog.is_projector(p.name)) \
            if folder.exists() else []
        local = [p for p in local
                 if not catalog.SHARD_RE.search(p.name)
                 or catalog.SHARD_RE.search(p.name).group(1) == "00001"]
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


def run(config_path=None, backend="auto", api_port=None):
    """Returns the process exit code."""
    path = Path(config_path) if config_path else config.CONFIG
    try:
        if config.ensure(path):
            say(f"Created {path}.")
            say("Open it in a text editor, put the model to load after “model =”, "
                "save it, and start headless mode again.")
            return 2
        settings = config.load(path)
        if api_port:
            settings.api_port = api_port
        say(f"opStudio headless · settings from {path}")
        if settings.page != "off" and settings.ui_port == settings.api_port:
            raise HeadlessError(f"[ui] port and [server] api_port are both "
                                f"{settings.api_port}: give them different numbers.")
        for port, what in ((settings.api_port, "api_port under [server]"),
                           (settings.ui_port, "port under [ui]")):
            if (what.startswith("port") and settings.page == "off") or not _port_in_use(port):
                continue
            raise HeadlessError(
                f"Port {port} is already in use (opStudio may already be running). Stop "
                f"it first (stop-opStudio.bat), or set another {what} in opstudio.ini.")
        served = None
        if settings.page != "off" and settings.use_https:
            try:
                served = tls.prepare(settings.cert_file, settings.key_file)
            except tls.TLSError as e:
                raise HeadlessError(str(e)) from e
        model = resolve_model(settings)
        engine = Engine(backend, settings.api_port)
        if engine.backend is None:
            raise HeadlessError(engine.problem)
        if not isinstance(engine.backend, ServerBackend):
            raise HeadlessError("Headless mode needs llama.cpp's llama-server (it serves the "
                                "API); run setup.bat, and don't use --backend python.")
        projector = catalog.find_projector(model) if settings.vision else None
        layers = "all" if settings.gpu_layers < 0 else settings.gpu_layers
        say(f"⏳ Loading {model.name} · context {settings.context} · GPU layers: {layers}"
            + (" · with its vision projector" if projector else "") + "…")
        try:
            engine.load(str(model), settings.context, settings.gpu_layers, projector)
        except Exception as e:
            raise HeadlessError(f"Couldn't load {model.name}:\n{e}") from e
    except (config.ConfigError, HeadlessError) as e:
        say(f"❌ {e}")
        return 1

    url = engine.backend.api_url
    say("")
    say(f"✅ Serving {model.name}")
    say(f"   OpenAI-compatible API: {url}  (this computer only; any model name works)")
    say(f"   e.g. curl {url}/chat/completions -H \"Content-Type: application/json\" "
        "-d \"{\\\"messages\\\":[{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"Hi\\\"}]}\"")
    if settings.page != "off":
        try:
            return _serve_page(engine, settings, served)
        finally:
            engine.unload()
            say("Stopped.")
    say("   Press Ctrl+C to stop (or run stop-opStudio.bat).")
    try:
        while True:
            time.sleep(1)
            proc = getattr(engine.backend, "proc", None)
            if proc is not None and proc.poll() is not None:
                say("❌ llama-server stopped unexpectedly. The end of its log:")
                say(engine.backend._tail_log(20))
                return 1
    except KeyboardInterrupt:
        say("\n⏹ Stopping…")
        return 0
    finally:
        engine.unload()
        say("Stopped.")


if __name__ == "__main__":
    sys.exit(run())
