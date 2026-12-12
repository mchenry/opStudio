"""Chat history: one JSON file per conversation in chats/, images in chats/images/<id>/.

A conversation is a list of turns:
    {"role": "user", "content": "text", "images": ["path", ...]}
    {"role": "assistant", "content": "answer", "thinking": "..."}
"""
import json
import shutil
import time
from pathlib import Path

from . import paths


def new_id():
    return time.strftime("%Y%m%d-%H%M%S")


def _file(chat_id):
    return paths.CHATS / f"{chat_id}.json"


def _image_dir(chat_id):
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
    f.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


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


def load(chat_id):
    d = json.loads(_file(chat_id).read_text(encoding="utf-8"))
    d["messages"] = normalize(d.get("messages"))
    return d


def delete(chat_id):
    f = _file(chat_id)
    if f.exists():
        f.unlink()
    shutil.rmtree(_image_dir(chat_id), ignore_errors=True)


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
