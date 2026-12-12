"""python -m opstudio [--port 7860] [--api-port 8081] [--backend auto|server|python]"""
import argparse
import atexit

from . import paths


def main():
    ap = argparse.ArgumentParser(prog="opstudio", description="Run local GGUF models.")
    ap.add_argument("--host", default="127.0.0.1",
                    help="UI address (default local only; 0.0.0.0 exposes it on your network)")
    ap.add_argument("--port", type=int, default=7860, help="UI port")
    ap.add_argument("--api-port", type=int, default=8081,
                    help="port for llama-server's OpenAI-compatible API")
    ap.add_argument("--backend", choices=["auto", "server", "python"], default="auto")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = ap.parse_args()

    paths.ensure()
    from .app import build_app       # imported late so --help is fast
    from .engine import Engine

    engine = Engine(args.backend, args.api_port)
    atexit.register(engine.unload)   # never leave llama-server holding VRAM
    demo = build_app(engine)
    demo.queue().launch(server_name=args.host, server_port=args.port,
                        inbrowser=not args.no_browser,
                        allowed_paths=[str(paths.CHATS)])   # lets the chat show saved images


if __name__ == "__main__":
    main()
