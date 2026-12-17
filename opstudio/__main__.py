"""python -m opstudio [--port 7860] [--api-port 8081] [--backend auto|server|python]

Also runs windowless under pythonw.exe (what opStudio.bat and the opStudio
shortcut use): output goes to logs/opstudio.log, startup errors appear in a
message box, and the app is stopped with its Quit button.

If opStudio is already running, starting it again reopens its browser tab. If the
running copy is an older version (e.g. after a git pull), it offers to stop it and
start the new one instead, so you never keep looking at old code.
"""
import argparse
import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser

from . import paths, version

RUNNING = paths.LOGS / "running.json"     # which opStudio is running: pid, port, version


_windowless = False     # started by pythonw (no console), even after output goes to a log


def _no_console():
    return _windowless or sys.stdout is None or sys.stderr is None


def _log_name(argv=None):
    """Headless mode logs on its own (logs/headless.log), so its addresses and errors
    are easy to find; the normal app logs to logs/opstudio.log."""
    return "headless.log" if "--headless" in (argv or sys.argv) else "opstudio.log"


def _redirect_output():
    """pythonw has no stdout/stderr; libraries that print would crash without them."""
    global _windowless
    _windowless = True      # remembered: once redirected, stdout no longer says so
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    log = open(paths.LOGS / _log_name(), "a", encoding="utf-8", buffering=1)
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} · {' '.join(sys.argv[1:])}\n")
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log


def _headless_notify(kind, text, tray=None):
    """Headless mode with no window (headless-background.bat): say how it went in a
    pop-up, since there's no console to read. "ready" is a notification from the tray
    icon when there is one, else a pop-up that doesn't wait for OK."""
    log = paths.LOGS / "headless.log"
    if kind == "error":
        _message_box(f"opStudio headless couldn't run:\n\n{text}\n\nDetails: {log}")
    elif kind == "created":
        _info_box(text)
    elif kind == "ready" and tray is not None and tray.icon is not None:
        tray.notify("Running in the background. Right-click this icon, near the clock, "
                    "for its addresses and to quit.")
    elif kind == "ready":
        threading.Thread(target=_info_box, daemon=True, args=(
            "opStudio headless is running in the background.\n\n" + text
            + f"\n\nTo stop it: double-click stop-opStudio.bat.\nLog: {log}"
            + "\n\nFor an icon near the clock instead of this message, run setup.bat "
              "again.",),
            name="ready-box").start()


def _info_box(text):
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "opStudio", 0x40)   # MB_ICONINFORMATION


def _message_box(text):
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "opStudio", 0x10)   # MB_ICONERROR


def _ask(text):
    """Yes/No question: a message box when there's no console, else a prompt."""
    if _no_console():
        if os.name == "nt":
            import ctypes
            return ctypes.windll.user32.MessageBoxW(None, text, "opStudio", 0x24) == 6  # YESNO
        return False
    print(text)
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            return input("[Y/n] ").strip().lower() in ("", "y", "yes")
        except (EOFError, KeyboardInterrupt):     # Ctrl+Z / Ctrl+D / Ctrl+C: no
            print()
            return False
    return False


def _already_running(host, port):
    target = "127.0.0.1" if host in ("0.0.0.0", "") else host
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((target, port)) == 0


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15,
                              **({"creationflags": subprocess.CREATE_NO_WINDOW}
                                 if os.name == "nt" else {})).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _process_name(pid):
    """The program name of a running process, or None if there's no such process."""
    if not pid:
        return None
    if os.name == "nt":
        out = _run(["tasklist", "/fi", f"PID eq {int(pid)}", "/fo", "csv", "/nh"]).strip()
        if not out.startswith('"'):
            return None                       # "INFO: No tasks are running..."
        return out.split('","')[0].strip('"')
    return _run(["ps", "-p", str(int(pid)), "-o", "comm="]).strip() or None


def _pid_on_port(port):
    """The process listening on a local TCP port, or None."""
    if os.name == "nt":
        for line in _run(["netstat", "-ano", "-p", "TCP"]).splitlines():
            parts = line.split()
            if (len(parts) >= 5 and parts[0] == "TCP" and parts[3] == "LISTENING"
                    and parts[1].rsplit(":", 1)[-1] == str(port)):
                return int(parts[4])
        return None
    out = _run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"]).split()
    return int(out[0]) if out else None


def _stop_process(pid):
    """Stop a process and everything it started (its llama-server / sd-server too)."""
    if os.name == "nt":
        _run(["taskkill", "/pid", str(int(pid)), "/t", "/f"])
    else:
        try:
            os.kill(int(pid), signal.SIGTERM)
        except OSError:
            pass


def _wait_until_free(host, port, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _already_running(host, port):
            return True
        time.sleep(0.5)
    return False


def _read_running(port):
    try:
        info = json.loads(RUNNING.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) and info.get("port") == port else None


def _write_running(port):
    try:
        RUNNING.write_text(json.dumps({
            "pid": os.getpid(), "port": port, "code": version.code_id(),
            "commit": version.commit(), "started": time.strftime("%Y-%m-%d %H:%M")}),
            encoding="utf-8")
    except OSError:
        pass


def _clear_running():
    """Remove running.json at exit, if it's ours. (Quit skips this; a stale file is
    harmless because the pid and port are checked.)"""
    try:
        info = json.loads(RUNNING.read_text(encoding="utf-8"))
        if info.get("pid") == os.getpid():
            RUNNING.unlink()
    except (OSError, ValueError, AttributeError):
        pass


def _handle_running(host, port, url, open_browser):
    """Something is on our port. Returns True if this launch should go ahead and start
    opStudio (an older copy was stopped), False if it should just stop here."""
    info = _read_running(port)
    pid = _pid_on_port(port) or (info or {}).get("pid")
    name = _process_name(pid)
    if info and info.get("pid") != pid:
        info = None                            # the file is about some earlier run
    if info and info.get("code") == version.code_id():
        print(f"opStudio is already running at {url}")
        if open_browser:
            webbrowser.open(url)
        return False
    if not name or "python" not in name.lower():
        raise RuntimeError(
            f"Port {port} is already in use by another program"
            + (f" ({name}, process {pid})" if name else "")
            + f". Close it, or start opStudio on another port: start.bat --port {port + 1}")
    if not info:
        what = f"An older opStudio is still running (process {pid})."
    elif info.get("commit") and info.get("commit") == version.commit():
        what = (f"An opStudio started {info.get('started', 'earlier')} is still running, "
                "and its files have changed since.")
    else:
        what = (f"An older opStudio is still running (version "
                f"{info.get('commit') or 'unknown'}, started {info.get('started', '?')}).")
    if not _ask(f"{what}\n\nStop it and start this version ({version.label()})?"):
        if open_browser:
            webbrowser.open(url)
        return False
    _stop_process(pid)
    if not _wait_until_free(host, port):
        raise RuntimeError(
            f"Couldn't stop the old opStudio (process {pid}). Double-click "
            "stop-opStudio.bat in the opStudio folder, or run:\n"
            f"taskkill /f /t /pid {pid}")
    return True


def _prepare_https(config_path):
    """The certificate for HTTPS: cert_file/key_file from opstudio.ini if set, else
    opStudio's own. Problems stop the start with a message (as a pop-up when there's
    no console)."""
    from . import config, tls
    cert_file = key_file = ""
    try:
        cfg = config.load(config_path or config.CONFIG, headless=False)
        cert_file, key_file = cfg.cert_file, cfg.key_file
    except config.ConfigError:
        pass                             # no or broken opstudio.ini: opStudio's own certificate
    try:
        return tls.prepare(cert_file, key_file)
    except tls.TLSError as e:
        raise RuntimeError(str(e)) from None


def main():
    ap = argparse.ArgumentParser(prog="opstudio", description="Run local GGUF models.")
    ap.add_argument("--host", default="127.0.0.1",
                    help="UI address (default local only; 0.0.0.0 exposes it on your network)")
    ap.add_argument("--port", type=int, default=7860, help="UI port")
    ap.add_argument("--https", choices=["auto", "yes", "no"], default="auto",
                    help="serve the page over HTTPS (auto: when --host opens it to the "
                         "network; uses cert_file/key_file from opstudio.ini if set, else "
                         "a certificate opStudio makes)")
    ap.add_argument("--api-port", type=int, default=None,
                    help="port for llama-server's OpenAI-compatible API (default 8081; "
                         "headless mode: api_port in opstudio.ini)")
    ap.add_argument("--backend", choices=["auto", "server", "python"], default="auto")
    ap.add_argument("--image-port", type=int, default=8091,
                    help="port for the image engine (stable-diffusion.cpp's sd-server)")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    ap.add_argument("--headless", action="store_true",
                    help="no browser page: load the model named in opstudio.ini and serve "
                         "the local API until stopped")
    ap.add_argument("--config", default=None,
                    help="settings file: the model to load at start, and for headless "
                         "mode (default: opstudio.ini in the opStudio folder)")
    args = ap.parse_args()

    paths.ensure()
    if args.headless:
        from .headless import run
        if not _no_console():
            sys.exit(run(args.config, args.backend, args.api_port))
        from . import tray
        icon = tray.Tray()
        icon.start()                     # no icon: pop-ups say it all
        try:
            code = run(args.config, args.backend, args.api_port, tray=icon,
                       notify=lambda kind, text: _headless_notify(kind, text, icon))
        finally:
            tray.hide()
        sys.exit(code)
    local_only = args.host in ("127.0.0.1", "localhost", "::1")
    served = None
    if args.https == "yes" or (args.https == "auto" and not local_only):
        served = _prepare_https(args.config)
    scheme = "https" if served else "http"
    url = f"{scheme}://127.0.0.1:{args.port}/?__theme=dark"     # dark mode by default
    if _already_running(args.host, args.port):
        if not _handle_running(args.host, args.port, url, not args.no_browser):
            return

    from .app import build_app       # imported late so --help is fast
    from . import config
    from .engine import Engine
    from .gpuswap import GpuSwap
    from .imagegen import ImageEngine
    from .startup import StartupLoad

    # opstudio.ini (if any) names a model to load now, and the API port
    engine, startup = StartupLoad.from_config(lambda port: Engine(args.backend, port),
                                              args.config, args.api_port)
    images = ImageEngine(args.image_port)
    atexit.register(engine.unload)   # never leave llama-server holding VRAM
    atexit.register(images.stop)     # ...or sd-server
    if config.unload_chat(args.config):
        images.swap = GpuSwap(engine, images)
        atexit.register(images.swap.close)
    demo = build_app(engine, images, startup)
    _write_running(args.port)
    atexit.register(_clear_running)
    demo.queue().launch(server_name=args.host, server_port=args.port,
                        prevent_thread_lock=True,   # so the tab can open in dark mode
                        # lets the chat show saved images and the Image tab its pictures
                        allowed_paths=[str(paths.CHATS), str(paths.IMAGES),
                                       str(paths.VIDEOS)],
                        **(served.launch_args() if served else {}))
    if not local_only:
        print(f"opStudio is open to the network at {scheme}://<this computer's address>:"
              f"{args.port}", flush=True)
        for line in (served.notes() if served else
                     ["⚠️ --https no: the page travels unencrypted on the network."]):
            print(f"  {line}", flush=True)
    if startup:
        startup.start()              # in the background: the page is usable meanwhile
    if not args.no_browser:
        webbrowser.open(url)
    demo.block_thread()


if __name__ == "__main__":
    windowless = _no_console()
    if windowless:
        _redirect_output()
    try:
        main()
    except Exception:
        traceback.print_exc()
        if windowless:
            _message_box("opStudio couldn't start:\n\n"
                         f"{traceback.format_exc(limit=3)}\n"
                         f"Full details: {paths.LOGS / _log_name()}")
        sys.exit(1)
