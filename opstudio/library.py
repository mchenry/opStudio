"""Saved pictures and videos: list them newest first, delete one.

Deleting only ever removes a file directly inside the given folder (images/ or
videos/), whatever path the page sends.
"""
from pathlib import Path

PICTURE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
VIDEO_EXTS = (".mp4", ".webm", ".avi", ".mov", ".gif")


def saved(folder, exts, limit=200):
    """Paths (str) of the files in `folder` with one of `exts`, newest first."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p) for p in files[:limit]]


def delete(path, folder):
    """Delete `path` for good if it's a file directly inside `folder`. Returns its
    name. Raises ValueError for anything else."""
    if not path:
        raise ValueError("Nothing is selected.")
    folder = Path(folder).resolve()
    target = Path(path).resolve()
    if target.parent != folder or not target.is_file():
        raise ValueError(f"{Path(path).name} isn't a saved file in {folder}.")
    target.unlink()
    return target.name
