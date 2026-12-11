"""Model discovery (Hugging Face), downloads, and the local model library."""
import re
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from . import paths
from .hardware import GIB

_api = HfApi()   # picks up HF_TOKEN from the environment for gated models

# "model-00001-of-00003.gguf" — big models are split into shards
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QUANT_TOKEN_RE = re.compile(r"^(I?Q\d\w*|BF16|F16|F32|MXFP4\w*)$", re.IGNORECASE)


@dataclass
class Variant:
    key: str                      # filename (shard suffix removed)
    quant: str
    files: list = field(default_factory=list)
    size: int = 0


def quant_of(filename):
    stem = Path(SHARD_RE.sub(".gguf", filename)).name[:-len(".gguf")]
    for tok in reversed(re.split(r"[.\-]", stem)):
        if QUANT_TOKEN_RE.match(tok):
            return tok.upper()
    return "?"


def fmt_count(n):
    n = n or 0
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}k"
    return str(n)


def search(query, limit=30):
    """GGUF repos on Hugging Face matching `query`, most downloaded first."""
    kwargs = dict(search=(query or "").strip() or None, filter="gguf",
                  sort="downloads", limit=limit)
    try:
        models = list(_api.list_models(direction=-1, **kwargs))
    except TypeError:         # newer huggingface_hub dropped `direction`
        models = list(_api.list_models(**kwargs))
    models.sort(key=lambda m: getattr(m, "downloads", 0) or 0, reverse=True)
    return [(m.id, getattr(m, "downloads", 0) or 0, getattr(m, "likes", 0) or 0)
            for m in models]


def _sibling_size(s):
    if getattr(s, "size", None):
        return s.size
    lfs = getattr(s, "lfs", None)
    if isinstance(lfs, dict):
        return lfs.get("size") or 0
    return getattr(lfs, "size", 0) or 0


def repo_variants(repo_id):
    """The downloadable GGUF variants (one per quantization) in a repo."""
    info = _api.model_info(repo_id, files_metadata=True)
    groups = {}
    for s in info.siblings or []:
        name = s.rfilename
        low = name.lower()
        if not low.endswith(".gguf") or "mmproj" in low:   # skip vision projectors
            continue
        key = SHARD_RE.sub(".gguf", name)
        v = groups.setdefault(key, Variant(key=key, quant=quant_of(name)))
        v.files.append(name)
        v.size += _sibling_size(s)
    for v in groups.values():
        v.files.sort()
    return sorted(groups.values(), key=lambda v: v.size)


def repo_dir(repo_id):
    return paths.MODELS / repo_id.replace("/", "__")


def download(repo_id, files):
    """Download every file of a variant; returns the path to load (first shard)."""
    dest = repo_dir(repo_id)
    for f in files:
        hf_hub_download(repo_id, f, local_dir=dest)
    return str((dest / sorted(files)[0]).resolve())


def model_size(path):
    """Bytes on disk for a model, summing all shards of a split model."""
    p = Path(path)
    m = SHARD_RE.search(p.name)
    if not m:
        return p.stat().st_size if p.exists() else 0
    prefix = p.name[:m.start()]
    return sum(q.stat().st_size for q in p.parent.glob(f"{prefix}-*-of-{m.group(2)}.gguf"))


def local_models():
    """[(label, path)] for every downloaded model, newest repo names sorted."""
    out = []
    if not paths.MODELS.exists():
        return out
    for p in sorted(paths.MODELS.rglob("*.gguf")):
        if ".cache" in p.parts or "mmproj" in p.name.lower():
            continue
        m = SHARD_RE.search(p.name)
        if m and m.group(1) != "00001":          # list split models once
            continue
        rel = p.relative_to(paths.MODELS)
        repo = rel.parts[0].replace("__", "/") if len(rel.parts) > 1 else "(local)"
        size = model_size(p) / GIB
        out.append((f"{repo} · {p.name} ({size:.1f} GB)", str(p.resolve())))
    return out
