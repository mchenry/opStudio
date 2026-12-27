"""Inference engines.

Two backends share one interface:

* ServerBackend (default) runs llama.cpp's official `llama-server` as a child
  process and streams from its OpenAI-compatible API. Prebuilt Windows CUDA
  builds are published with every llama.cpp release, so new model
  architectures work without compiling anything, and unloading a model is
  just stopping the process (VRAM is reliably freed). While a model is loaded
  the same API is available to other programs.

* PythonBackend runs the model in-process with llama-cpp-python. Optional:
  `pip install llama-cpp-python` with a CUDA wheel, then `--backend python`.
"""
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import httpx

from . import paths, winjob
from .hardware import no_window


def find_llama_server():
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    if paths.BIN.exists():
        hits = sorted(paths.BIN.rglob(exe))
        if hits:
            return hits[0]
    found = shutil.which("llama-server")
    return Path(found) if found else None


def python_backend_available():
    return importlib.util.find_spec("llama_cpp") is not None


class ServerBackend:
    name = "llama.cpp server"
    supports_vision = True      # via --mmproj; images arrive as OpenAI image_url parts

    def __init__(self, exe, port):
        self.exe = Path(exe)
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.proc = None
        self._log = None

    @property
    def api_url(self):
        return f"{self.base}/v1"

    def _tail_log(self, n=25):
        try:
            lines = (paths.LOGS / "llama-server.log").read_text(
                encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-n:])
        except OSError:
            return ""

    def load(self, model_path, n_ctx, n_gpu_layers, projector=None):
        self.unload()
        paths.LOGS.mkdir(parents=True, exist_ok=True)
        self._log = open(paths.LOGS / "llama-server.log", "w",
                         encoding="utf-8", errors="replace")
        cmd = [str(self.exe), "-m", str(model_path),
               "-c", str(n_ctx),
               "-ngl", str(999 if n_gpu_layers < 0 else n_gpu_layers),
               "--host", "127.0.0.1", "--port", str(self.port),
               "--jinja"]          # use the model's own chat template
        if projector:
            cmd += ["--mmproj", str(projector)]
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT,
                                     cwd=str(self.exe.parent), **no_window())
        winjob.adopt(self.proc)    # Windows: stops with opStudio, however it ends
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = self._tail_log()
                self.unload()
                raise RuntimeError(f"llama-server exited while loading.\n\n{tail}")
            try:
                if httpx.get(f"{self.base}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass           # still starting / still loading weights (503)
            time.sleep(0.5)
        self.unload()
        raise RuntimeError("Timed out waiting for llama-server to load the model.")

    def busy(self):
        """True while llama-server is answering anyone (the page or an API client)."""
        try:
            r = httpx.get(f"{self.base}/slots", timeout=5)
            return r.status_code == 200 and any(s.get("is_processing") for s in r.json())
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            return False

    def abort_load(self):
        proc = self.proc
        if proc is not None:
            proc.terminate()            # load() notices and raises

    def unload(self):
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

    def stream(self, messages, temperature, top_p, max_tokens):
        """Yields (reasoning_delta, content_delta, timings_or_None)."""
        payload = {"messages": messages, "stream": True, "temperature": temperature,
                   "top_p": top_p, "max_tokens": max_tokens}
        timeout = httpx.Timeout(None, connect=10)
        with httpx.stream("POST", f"{self.base}/v1/chat/completions",
                          json=payload, timeout=timeout) as r:
            if r.status_code != 200:
                r.read()
                raise RuntimeError(f"server error {r.status_code}: {r.text[:500]}")
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                timings = obj.get("timings")
                choices = obj.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                yield (delta.get("reasoning_content") or "",
                       delta.get("content") or "", timings)


class PythonBackend:
    name = "llama-cpp-python"
    api_url = None
    supports_vision = False     # needs a model-specific chat handler; not wired up

    def __init__(self):
        self.llm = None
        self._one = threading.Lock()    # it can only write one reply at a time

    def load(self, model_path, n_ctx, n_gpu_layers, projector=None):
        self.unload()
        from llama_cpp import Llama
        self.llm = Llama(model_path=str(model_path), n_ctx=n_ctx,
                         n_gpu_layers=n_gpu_layers, verbose=False)

    def busy(self):
        return False                    # Engine counts its own chats

    def abort_load(self):
        pass                            # can't be interrupted

    def unload(self):
        if self.llm is not None:
            close = getattr(self.llm, "close", None)
            if close:
                close()
            self.llm = None
            gc.collect()      # release VRAM before the next model loads

    def stream(self, messages, temperature, top_p, max_tokens):
        with self._one:
            for chunk in self.llm.create_chat_completion(
                    messages=messages, stream=True, temperature=temperature,
                    top_p=top_p, max_tokens=max_tokens):
                delta = chunk["choices"][0].get("delta", {})
                yield "", delta.get("content") or "", None


def split_think(reasoning, content):
    """Separate a reasoning model's thinking from its answer.

    Returns (thinking, answer, thinking_done). Handles both servers that send
    reasoning in its own field and models that inline <think>...</think>.
    """
    if reasoning:
        return reasoning, content, bool(content)
    s = content.lstrip()
    if s.startswith("<think>"):
        body = s[len("<think>"):]
        end = body.find("</think>")
        if end == -1:
            return body, "", False
        return body[:end], body[end + len("</think>"):].lstrip(), True
    if "</think>" in content:          # template opened <think> in the prompt
        think, _, answer = content.partition("</think>")
        return think, answer.lstrip(), True
    return "", content, True


class Engine:
    def __init__(self, backend="auto", api_port=8081):
        self.backend = None
        self.problem = None
        exe = find_llama_server()
        if backend in ("auto", "server") and exe:
            self.backend = ServerBackend(exe, api_port)
        elif backend in ("auto", "python") and python_backend_available():
            self.backend = PythonBackend()
        elif backend == "server":
            self.problem = "llama-server not found — run setup (it downloads llama.cpp)."
        elif backend == "python":
            self.problem = "llama-cpp-python is not installed."
        else:
            self.problem = ("No inference engine found — run setup (it downloads "
                            "llama.cpp), or install llama-cpp-python.")
        self.model_path = None
        self.n_ctx = None
        self.n_gpu_layers = None
        self.projector = None
        self.projector_ignored = False
        self.aside = None       # load() arguments of a model set aside (see gpuswap)
        self.aside_problem = None   # why it couldn't be loaded again
        self._chats = 0         # replies being streamed now
        self._lock = threading.Lock()

    @property
    def loaded(self):
        return self.model_path is not None

    @property
    def vision(self):
        """True when the loaded model can take images."""
        return self.loaded and self.projector is not None

    @property
    def model_name(self):
        return Path(self.model_path).name if self.model_path else None

    def describe(self):
        if self.backend is None:
            return f"⚠️ {self.problem}"
        # the path is in its own span so phones can hide it (it's long)
        where = (f'<span class="ops-path"> (<code>{self.backend.exe}</code>)</span>'
                 if isinstance(self.backend, ServerBackend) else "")
        return f"**Engine:** {self.backend.name}{where}"

    def load(self, model_path, n_ctx, n_gpu_layers, projector=None):
        if self.backend is None:
            raise RuntimeError(self.problem)
        with self._lock:
            self.aside = None
            self._load_locked(model_path, n_ctx, n_gpu_layers, projector)

    def _load_locked(self, model_path, n_ctx, n_gpu_layers, projector):
        use = projector if self.backend.supports_vision else None
        self.model_path = self.projector = None
        self.backend.load(model_path, n_ctx, n_gpu_layers, use)
        self.model_path, self.n_ctx, self.n_gpu_layers = model_path, n_ctx, n_gpu_layers
        self.projector = use
        self.projector_ignored = bool(projector) and not use

    def unload(self):
        if self.backend is None:
            return
        with self._lock:
            self.aside = None
            self.model_path = None
            self.backend.unload()

    # ---------- making room for pictures and videos (gpuswap) ----------

    def busy(self):
        """True while a reply is being written."""
        return self.loaded and (self._chats > 0 or self.backend.busy())

    @property
    def loading(self):
        """True while a model is being loaded or unloaded."""
        return self._lock.locked()

    def abort_load(self):
        if self.backend is not None:
            self.backend.abort_load()

    def set_aside(self):
        """Unload the model but remember it for bring_back(). Returns its name, or None
        when none was loaded. Waits for a load in progress."""
        if self.backend is None:
            return None
        with self._lock:
            if not self.loaded:
                return None
            name = self.model_name
            self.aside = (self.model_path, self.n_ctx, self.n_gpu_layers, self.projector)
            self.aside_problem = None
            self.model_path = None          # first: the process stopping is no crash
            self.backend.unload()
            return name

    def bring_back(self):
        """Load the model set aside again. Returns its name, or None if there's none
        (unloaded or replaced by hand meanwhile). On failure it stays set aside."""
        with self._lock:
            if self.aside is None:
                return None
            try:
                self._load_locked(*self.aside)
            except Exception as e:
                self.aside_problem = str(e)
                raise
            self.aside = None
            return self.model_name

    @property
    def aside_name(self):
        aside = self.aside
        return Path(aside[0]).name if aside else None

    def status(self):
        if not self.loaded:
            if self.aside_name and self.aside_problem:
                return (f"⚠️ **{self.aside_name}** couldn't be loaded again after a picture "
                        "or video. Load it with the button above (or it's tried again after "
                        f"the next one).\n\n```\n{self.aside_problem}\n```")
            if self.aside_name:
                return (f"⏸ **{self.aside_name}** is unloaded to give the GPU to a picture "
                        "or video. It loads again by itself afterwards.")
            return "No model loaded."
        layers = "all" if self.n_gpu_layers < 0 else self.n_gpu_layers
        text = (f"✅ **{self.model_name}** · context {self.n_ctx} · "
                f"GPU layers: {layers}")
        if self.vision:
            text += f"\n\n🖼 Images enabled (`{Path(self.projector).name}`) — attach them in the message box."
        elif self.projector_ignored:
            text += f"\n\nText only: the {self.backend.name} backend can't use the vision projector."
        if self.backend.api_url:
            text += (f"\n\nOpenAI-compatible API while loaded: `{self.backend.api_url}` "
                     "(local only; any model name works)")
        return text

    def chat(self, messages, temperature=0.7, top_p=0.95, max_tokens=2048):
        """Stream a reply. Yields dicts with cumulative thinking/answer and stats."""
        if not self.loaded:
            raise RuntimeError("No model loaded.")
        self._chats += 1
        try:
            yield from self._chat(messages, temperature, top_p, max_tokens)
        finally:
            self._chats -= 1

    def _chat(self, messages, temperature, top_p, max_tokens):
        reasoning = content = ""
        timings = None
        pieces = 0
        t0 = time.perf_counter()
        first = None
        for r, c, tm in self.backend.stream(messages, temperature, top_p, max_tokens):
            if (r or c) and first is None:
                first = time.perf_counter()
            if r or c:
                pieces += 1
            reasoning += r
            content += c
            timings = tm or timings
            thinking, answer, done = split_think(reasoning, content)
            yield {"thinking": thinking, "answer": answer, "thinking_done": done,
                   "stats": "generating…"}
        end = time.perf_counter()
        if timings and timings.get("predicted_per_second"):
            tps, n = timings["predicted_per_second"], timings.get("predicted_n", pieces)
        else:
            gen = max(end - (first or end), 1e-6)
            tps, n = pieces / gen, pieces
        ttft = (first - t0) if first else 0.0
        thinking, answer, done = split_think(reasoning, content)
        yield {"thinking": thinking, "answer": answer, "thinking_done": True,
               "stats": f"{n} tokens · {tps:.1f} tok/s · first token {ttft:.2f}s"}
