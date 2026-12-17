"""An OpenAI-compatible images API for headless mode, in front of the image engine
(sd-server). It listens on this computer only and runs one picture at a time.

    POST /v1/images/generations   {"prompt": "...", "size": "1024x1024", "n": 1}
    POST /v1/images/edits         JSON {"prompt", "image": <base64 or [base64, ...]>}
                                  or multipart/form-data (image / image[] files), as
                                  OpenAI's clients send it
    GET  /v1/models               the image model being served

Answers {"created": ..., "data": [{"b64_json": "..."}]} like OpenAI's. Extras that
OpenAI's API doesn't have: negative_prompt, steps, cfg_scale, seed, strength (how
much a picture changes when the model can't edit by instruction and reworks it).
Every picture is also saved in opStudio's images folder, as on the Image tab.
"""
import base64
import json
import threading
import time
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BODY = 64 * 1024 * 1024        # enough for a few large pictures in base64
MAX_N = 4
MIN_SIDE, MAX_SIDE = 256, 2048


class RequestError(Exception):
    """A bad request: answered with 400 and this message."""


def parse_size(size, kit):
    """(width, height) from "1024x768" (or "auto"/empty: the model's usual size),
    rounded to what the model needs and kept within 256..2048."""
    if not size or str(size).lower() == "auto":
        w = h = kit.size
    else:
        try:
            w, h = (int(x) for x in str(size).lower().split("x"))
        except ValueError:
            raise RequestError(f"size must look like 1024x1024, not “{size}”.") from None
    step = kit.size_multiple

    def snap(v):
        v = max(MIN_SIDE, min(MAX_SIDE, v))
        return max(step, round(v / step) * step)
    return snap(w), snap(h)


def _number(body, key, kind, default):
    raw = body.get(key)
    if raw in (None, ""):
        return default
    try:
        return kind(raw)
    except (TypeError, ValueError):
        raise RequestError(f"{key} must be a number, not “{raw}”.") from None


def _pictures(value):
    """PNG/JPEG bytes from a base64 string (a data: URL is fine) or a list of them."""
    items = value if isinstance(value, list) else [value]
    out = []
    for item in items:
        if isinstance(item, bytes):
            out.append(item)
            continue
        if isinstance(item, dict):                 # {"image_url": "data:..."} / {"b64_json"}
            item = item.get("b64_json") or item.get("image_url") or item.get("url") or ""
        text = str(item or "")
        if text.startswith("data:"):
            text = text.split(",", 1)[-1]
        if not text:
            continue
        if text.startswith(("http://", "https://")):
            raise RequestError("Send the picture itself (base64), not a web address.")
        try:
            out.append(base64.b64decode(text, validate=False))
        except ValueError:
            raise RequestError("image must be base64-encoded picture data.") from None
    return out


def parse_multipart(content_type, raw):
    """{field: value} from a multipart/form-data body; file fields become bytes, and
    repeated fields (image[], several image) a list."""
    msg = BytesParser(policy=HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + raw)
    if not msg.is_multipart():
        raise RequestError("The form data couldn't be read.")
    fields = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        name = name.removesuffix("[]")
        data = part.get_payload(decode=True) or b""
        value = data if part.get_filename() else data.decode("utf-8", "replace")
        if name in fields:
            prev = fields[name]
            fields[name] = (prev if isinstance(prev, list) else [prev]) + [value]
        else:
            fields[name] = value
    return fields


class ImageAPI:
    def __init__(self, images, model_path, kit, port, host="127.0.0.1"):
        self.images = images            # imagegen.ImageEngine
        self.model_path = str(model_path)
        self.kit = kit
        self.port = port
        self.host = host
        self.busy = threading.Lock()    # one picture at a time: the GPU is shared
        self.server = None

    @property
    def url(self):
        return f"http://{self.host}:{self.port}/v1"

    # ---------- the work ----------

    def models(self):
        return {"object": "list", "data": [{
            "id": Path(self.model_path).name, "object": "model", "owned_by": "opStudio",
            "created": int(Path(self.model_path).stat().st_mtime)}]}

    def generate(self, body, edit=False):
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise RequestError("prompt is required.")
        kit = self.kit
        width, height = parse_size(body.get("size"), kit)
        n = _number(body, "n", int, 1)
        if not 1 <= n <= MAX_N:
            raise RequestError(f"n must be between 1 and {MAX_N}.")
        pictures = _pictures(body.get("image")) if edit else []
        if edit and not pictures:
            raise RequestError("image is required for an edit.")
        editing = bool(pictures) and kit.edit
        cfg_default = kit.edit_cfg if (editing and kit.edit_cfg is not None) else kit.cfg
        cfg = _number(body, "cfg_scale", float, None)
        if cfg is None:
            cfg = _number(body, "guidance_scale", float, cfg_default)
        steps = _number(body, "steps", int, kit.steps)
        seed = _number(body, "seed", int, -1)
        strength = _number(body, "strength", float, 0.6)
        fmt = str(body.get("response_format") or "b64_json").lower()
        if fmt not in ("b64_json", "url"):
            raise RequestError("response_format must be b64_json or url.")
        data = []
        # gpu() first: requests waiting their turn keep the chat model unloaded
        with self.images.gpu(), self.busy:
            for i in range(n):
                done = None
                for step in self.images.generate(
                        self.model_path, prompt, str(body.get("negative_prompt") or ""),
                        width, height, steps, cfg, seed if seed < 0 else seed + i,
                        picture=pictures[0] if pictures else None,
                        mode="edit" if editing else "rework", strength=strength,
                        more_pictures=pictures[1:] if editing else ()):
                    if step.get("done"):
                        done = step
                png = Path(done["image"]).read_bytes()
                b64 = base64.b64encode(png).decode("ascii")
                item = ({"b64_json": b64} if fmt == "b64_json"
                        else {"url": "data:image/png;base64," + b64})
                item["revised_prompt"] = prompt
                item["seed"] = done["seed"]
                data.append(item)
                print(f"🎨 {Path(done['image']).name} · {width}x{height} · "
                      f"{done['elapsed_s']:.0f} s", flush=True)
        return {"created": int(time.time()), "data": data}

    # ---------- the server ----------

    def start(self):
        api = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):          # quiet: generate() prints its own line
                pass

            def _send(self, code, payload):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _error(self, code, message, kind="invalid_request_error"):
                self._send(code, {"error": {"message": message, "type": kind}})

            def do_GET(self):
                path = self.path.split("?")[0].rstrip("/")
                if path in ("/v1/models", "/models"):
                    self._send(200, api.models())
                elif path in ("/health", "/v1/health"):
                    self._send(200, {"status": "ok"})
                else:
                    self._error(404, f"Nothing at {path}. Try POST /v1/images/generations.")

            def do_POST(self):
                path = self.path.split("?")[0].rstrip("/")
                edit = path in ("/v1/images/edits", "/images/edits")
                if not edit and path not in ("/v1/images/generations", "/images/generations"):
                    self._error(404, f"Nothing at {path}. This is opStudio's images API: "
                                "POST /v1/images/generations or /v1/images/edits.")
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                if not 0 < length <= MAX_BODY:
                    self._error(413 if length > MAX_BODY else 400,
                                "The request needs a body of at most 64 MB.")
                    return
                raw = self.rfile.read(length)
                ctype = self.headers.get("Content-Type") or ""
                try:
                    if ctype.startswith("multipart/form-data"):
                        body = parse_multipart(ctype, raw)
                    else:
                        body = json.loads(raw or b"{}")
                        if not isinstance(body, dict):
                            raise RequestError("The body must be a JSON object.")
                    self._send(200, api.generate(body, edit))
                except (RequestError, ValueError) as e:
                    self._error(400, str(e))
                except RuntimeError as e:          # the image engine's own message
                    self._error(500, str(e), "server_error")
                except Exception as e:
                    self._error(500, f"{type(e).__name__}: {e}", "server_error")

        self.server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True,
                         name="image-api").start()

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
