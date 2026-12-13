"""python -m opstudio [--port 7860] [--api-port 8081] [--backend auto|server|python]

Also runs windowless under pythonw.exe (what opStudio.bat and the opStudio
shortcut use): output goes to logs/opstudio.log, startup errors appear in a
message box, and the app is stopped with its Quit button.
"""
import argparse
import atexit
import os
import socket
import sys
import traceback
import webbrowser

from . import paths


def _no_console():
    return sys.stdout is None or sys.stderr is None


def _redirect_output():
    """pythonw has no stdout/stderr; libraries that print would crash without them."""
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    log = open(paths.LOGS / "opstudio.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log


def _message_box(text):
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "opStudio", 0x10)   # MB_ICONERROR


def _already_running(host, port):
    target = "127.0.0.1" if host in ("0.0.0.0", "") else host
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((target, port)) == 0


def main():
    ap = argparse.ArgumentParser(prog="opstudio", description="Run local GGUF models.")
    ap.add_argument("--host", default="127.0.0.1",
                    help="UI address (default local only; 0.0.0.0 exposes it on your network)")
    ap.add_argument("--port", type=int, default=7860, help="UI port")
    ap.add_argument("--api-port", type=int, default=8081,
                    help="port for llama-server's OpenAI-compatible API")
    ap.add_argument("--backend", choices=["auto", "server", "python"], default="auto")
    ap.add_argument("--image-port", type=int, default=8091,
                    help="port for the image engine (stable-diffusion.cpp's sd-server)")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = ap.parse_args()

    paths.ensure()
    url = f"http://127.0.0.1:{args.port}"
    if _already_running(args.host, args.port):
        print(f"opStudio is already running at {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return

    from .app import build_app       # imported late so --help is fast
    from .engine import Engine
    from .imagegen import ImageEngine

    engine = Engine(args.backend, args.api_port)
    images = ImageEngine(args.image_port)
    atexit.register(engine.unload)   # never leave llama-server holding VRAM
    atexit.register(images.stop)     # ...or sd-server
    demo = build_app(engine, images)
    demo.queue().launch(server_name=args.host, server_port=args.port,
                        inbrowser=not args.no_browser,
                        # lets the chat show saved images and the Image tab its pictures
                        allowed_paths=[str(paths.CHATS), str(paths.IMAGES)])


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
                         f"Full details: {paths.LOGS / 'opstudio.log'}")
        sys.exit(1)
