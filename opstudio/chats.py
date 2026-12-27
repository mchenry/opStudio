"""Chat history: one JSON file per conversation in chats/, images in chats/images/<id>/.

A conversation is a list of turns:
    {"role": "user", "content": "text", "images": ["path", ...]}
    {"role": "assistant", "content": "answer", "thinking": "..."}
"""
import functools
import json
import os
import shutil
import threading
import time
from pathlib import Path

from . import paths


_lock = threading.RLock()      # replies are saved from their own threads (see jobs)


def _locked(fn):
    @functools.wraps(fn)
    def run(*args):
        with _lock:
            return fn(*args)
    return run


def new_id():
    base = chat_id = time.strftime("%Y%m%d-%H%M%S")
    n = 1
    while _file(chat_id).exists():       # another page started one this second
        n += 1
        chat_id = f"{base}-{n}"
    return chat_id


def _check(chat_id):
    """The page sends the id back, so make sure it's a plain name, not a path."""
    if not chat_id or chat_id.startswith(".") or any(c in chat_id for c in '/\\:\0'):
        raise ValueError(f"“{chat_id}” isn't a chat id.")


def exists(chat_id):
    try:
        return _file(chat_id).exists()
    except ValueError:
        return False


def _file(chat_id):
    _check(chat_id)
    return paths.CHATS / f"{chat_id}.json"


def _image_dir(chat_id):
    _check(chat_id)
    return paths.CHATS / "images" / chat_id


def store_images(chat_id, files):
    """Copy uploaded images (Gradio keeps them in a temp folder) next to the chat."""
    if not files:
        return []
    dest = _image_dir(chat_id)
    dest.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%H%M%S")
    out = []
    for i, f in enumerate(files):
        src = Path(f)
        target = dest / f"{stamp}-{i}{src.suffix.lower() or '.png'}"
        shutil.copyfile(src, target)
        out.append(str(target.resolve()))
    return out


def _title(conv):
    for m in conv:
        if m.get("role") == "user":
            text = " ".join(str(m.get("content") or "").split())
            if not text and m.get("images"):
                return "🖼 image"
            return text[:60] + ("…" if len(text) > 60 else "")
    return "(empty chat)"


@_locked
def save(chat_id, conv, system, model):
    paths.CHATS.mkdir(parents=True, exist_ok=True)
    f = _file(chat_id)
    created = None
    if f.exists():
        try:
            created = json.loads(f.read_text(encoding="utf-8")).get("created")
        except (OSError, ValueError):
            pass
    data = {"id": chat_id, "title": _title(conv), "model": model, "system": system,
            "created": created or time.strftime("%Y-%m-%d %H:%M"),
            "updated": time.strftime("%Y-%m-%d %H:%M"), "version": 2, "messages": conv}
    new = f.with_suffix(".tmp")          # never leave half a file behind
    text = json.dumps(data, ensure_ascii=False, indent=2)
    new.write_text(text, encoding="utf-8")
    try:
        os.replace(new, f)
    except PermissionError:              # Windows: something (antivirus) has f open
        f.write_text(text, encoding="utf-8")
        new.unlink(missing_ok=True)


def normalize(messages):
    """Turns from a saved chat, converting the first (display-format) save files."""
    conv, pending_thinking = [], ""
    for m in messages or []:
        role = m.get("role")
        content = m.get("content")
        content = content if isinstance(content, str) else ""
        if (m.get("metadata") or {}).get("title"):        # old format: thinking bubble
            pending_thinking = content
            continue
        if role == "user":
            conv.append({"role": "user", "content": content,
                         "images": list(m.get("images") or [])})
        elif role == "assistant":
            conv.append({"role": "assistant", "content": content,
                         "thinking": m.get("thinking") or pending_thinking})
            pending_thinking = ""
    return conv


@_locked
def load(chat_id):
    d = json.loads(_file(chat_id).read_text(encoding="utf-8"))
    d["messages"] = normalize(d.get("messages"))
    return d


@_locked
def delete(chat_id):
    f = _file(chat_id)
    if f.exists():
        f.unlink()
    shutil.rmtree(_image_dir(chat_id), ignore_errors=True)


@_locked
def choices():
    """[(label, id)] newest first, for a dropdown."""
    out = []
    if not paths.CHATS.exists():
        return out
    files = sorted(paths.CHATS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append((f"{d.get('updated', '')} · {d.get('title', f.stem)}", f.stem))
    return out
