"""Which version of opStudio this is.

commit(): the git commit the folder is on (read straight from .git, so git itself
isn't needed), e.g. "3bf84cb", or None outside a git checkout.
code_id(): a fingerprint of opStudio's own source files. It changes with any edit or
pull, so a new launch can tell whether an already-running opStudio is older.
"""
import hashlib
from functools import lru_cache

from .paths import ROOT

PKG = ROOT / "opstudio"


def _git_dir():
    git = ROOT / ".git"
    if git.is_file():                       # a worktree: ".git" names the real folder
        try:
            line = git.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if line.startswith("gitdir:"):
            git = (ROOT / line[len("gitdir:"):].strip()).resolve()
    return git if git.is_dir() else None


@lru_cache(maxsize=1)
def commit():
    git = _git_dir()
    if git is None:
        return None
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head[:7] or None          # detached HEAD
        ref = head[len("ref:"):].strip()
        loose = git / ref
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip()[:7] or None
        common = git
        if (git / "commondir").is_file():    # worktrees keep refs in the main .git
            common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
            if (common / ref).is_file():
                return (common / ref).read_text(encoding="utf-8").strip()[:7] or None
        packed = common / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0][:7]
    except OSError:
        pass
    return None


@lru_cache(maxsize=1)
def code_id():
    h = hashlib.sha1()
    for f in sorted(PKG.glob("*.py")):
        h.update(f.name.encode())
        try:
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
        except OSError:
            pass
    return h.hexdigest()[:10]


def label():
    """Short text for the page header."""
    return commit() or f"dev {code_id()[:7]}"
