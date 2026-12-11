"""Chat history saved as one JSON file per conversation in chats/."""
import json
import time

from . import paths


def new_id():
    return time.strftime("%Y%m%d-%H%M%S")


def _file(chat_id):
    return paths.CHATS / f"{chat_id}.json"


def _title(history):
    for m in history:
        if m.get("role") == "user":
            text = m.get("content")
            text = text if isinstance(text, str) else str(text)
            text = " ".join(text.split())
            return text[:60] + ("…" if len(text) > 60 else "")
    return "(empty chat)"


def save(chat_id, history, system, model):
    paths.CHATS.mkdir(parents=True, exist_ok=True)
    f = _file(chat_id)
    created = None
    if f.exists():
        try:
            created = json.loads(f.read_text(encoding="utf-8")).get("created")
        except (OSError, ValueError):
            pass
    data = {"id": chat_id, "title": _title(history), "model": model, "system": system,
            "created": created or time.strftime("%Y-%m-%d %H:%M"),
            "updated": time.strftime("%Y-%m-%d %H:%M"), "messages": history}
    f.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load(chat_id):
    return json.loads(_file(chat_id).read_text(encoding="utf-8"))


def delete(chat_id):
    f = _file(chat_id)
    if f.exists():
        f.unlink()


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
