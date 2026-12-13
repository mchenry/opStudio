"""Model discovery (Hugging Face), downloads, and the local model library."""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from . import hardware, modelinfo, paths
from . import progress as progress_mod
from .hardware import GIB

META_FILE = "opstudio-meta.json"   # cached model info saved next to each download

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
    """GGUF repos on Hugging Face matching `query`, most downloaded first.

    Returns [{"id", "downloads", "likes", "meta"}], meta from modelinfo.describe.
    """
    kwargs = dict(search=(query or "").strip() or None, filter="gguf",
                  sort="downloads", limit=limit)
    # "gguf" adds the parameter count, used to estimate size before opening a repo
    expand = ["downloads", "likes", "tags", "pipeline_tag", "gguf"]
    models = None
    for extra in ({"direction": -1, "expand": expand}, {"expand": expand},
                  {"direction": -1}, {}):     # older/newer huggingface_hub signatures
        try:
            models = list(_api.list_models(**extra, **kwargs))
            break
        except TypeError:
            continue
    models.sort(key=lambda m: getattr(m, "downloads", 0) or 0, reverse=True)
    return [{"id": m.id, "downloads": getattr(m, "downloads", 0) or 0,
             "likes": getattr(m, "likes", 0) or 0, "params": _params(m),
             "meta": modelinfo.from_hf(m)}
            for m in models]


def _params(m):
    g = getattr(m, "gguf", None)
    total = g.get("total") if isinstance(g, dict) else getattr(g, "total", None)
    return total if isinstance(total, (int, float)) and total > 0 else None


def fmt_params(n):
    if not n:
        return "?"
    return f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"


def _sibling_size(s):
    if getattr(s, "size", None):
        return s.size
    lfs = getattr(s, "lfs", None)
    if isinstance(lfs, dict):
        return lfs.get("size") or 0
    return getattr(lfs, "size", 0) or 0


def is_projector(name):
    """mmproj files are vision projectors: they let a model take images."""
    return "mmproj" in Path(name).name.lower()


def _projector_rank(name):
    """Prefer F16 (works everywhere), then BF16, then Q8, then anything else."""
    low = Path(name).name.lower()
    if "f16" in low and "bf16" not in low:
        return (0, low)
    if "bf16" in low:
        return (1, low)
    if "q8" in low:
        return (2, low)
    return (3, low)


def _model_info(repo_id, files=False):
    try:
        return _api.model_info(repo_id, files_metadata=files, securityStatus=True)
    except TypeError:          # older huggingface_hub without securityStatus
        return _api.model_info(repo_id, files_metadata=files)


def repo_details(repo_id):
    """(variants, projectors, meta) for a repo.

    variants: the downloadable models, one per quantization, smallest first.
    projectors: [(filename, size)] of vision projectors, best first; empty for
    text-only models.
    meta: maker / type / safety rating from modelinfo.describe.
    """
    info = _model_info(repo_id, files=True)
    groups, projectors = {}, []
    for s in info.siblings or []:
        name = s.rfilename
        if not name.lower().endswith(".gguf"):
            continue
        if is_projector(name):
            projectors.append((name, _sibling_size(s)))
            continue
        key = SHARD_RE.sub(".gguf", name)
        v = groups.setdefault(key, Variant(key=key, quant=quant_of(name)))
        v.files.append(name)
        v.size += _sibling_size(s)
    for v in groups.values():
        v.files.sort()
    projectors.sort(key=lambda p: _projector_rank(p[0]))
    meta = modelinfo.from_hf(info, has_projector=bool(projectors))
    return sorted(groups.values(), key=lambda v: v.size), projectors, meta


DETAILS_TTL = 600          # seconds to reuse a repo's file list
_details_cache = {}        # repo id -> (time fetched, repo_details result)


def repo_details_cached(repo_id):
    """repo_details, reused for a few minutes (failures are not cached)."""
    hit = _details_cache.get(repo_id)
    if hit and time.time() - hit[0] < DETAILS_TTL:
        return hit[1]
    result = repo_details(repo_id)
    _details_cache[repo_id] = (time.time(), result)
    return result


def details_many(repo_ids, workers=10):
    """{repo id: repo_details result, or the exception if it failed}, fetched in parallel."""
    def one(repo_id):
        try:
            return repo_id, repo_details_cached(repo_id)
        except Exception as e:      # offline, gated, deleted: show it on that row only
            return repo_id, e
    ids = list(dict.fromkeys(repo_ids))
    if not ids:
        return {}
    with ThreadPoolExecutor(max_workers=min(workers, len(ids))) as pool:
        return dict(pool.map(one, ids))


FLOAT_QUANTS = {"F16", "BF16", "F32"}            # unquantized: huge, barely better than Q8
LOW_QUANT_RE = re.compile(r"^(I?Q1|I?Q2|TQ)", re.IGNORECASE)   # too lossy to pick for you


def best_variant(variants, extra_bytes, n_ctx, gpu):
    """The file to suggest: the highest-quality one that fits fully on the GPU.

    "Highest quality" is the biggest file among the normal quants (Q3 to Q8):
    unquantized F16/BF16 and very lossy Q1/Q2 files are only picked when a repo
    has nothing else. If nothing fits, or there's no NVIDIA GPU to measure,
    Q4_K_M (the usual sweet spot), else the smallest file. extra_bytes is the
    vision projector, which shares the GPU with the model.
    """
    if not variants:
        return None
    normal = [v for v in variants if v.quant not in FLOAT_QUANTS] or list(variants)
    good = [v for v in normal if not LOW_QUANT_RE.match(v.quant)] or normal
    if gpu is not None:
        fitting = [v for v in good if hardware.fit_badge(
            hardware.estimate_need_gb(v.size + extra_bytes, n_ctx), gpu)[0] == "🟢"]
        if fitting:
            return max(fitting, key=lambda v: v.size)
    q4 = [v for v in good if v.quant == "Q4_K_M"]
    return min(q4 or good, key=lambda v: v.size)


def repo_dir(repo_id):
    return paths.MODELS / repo_id.replace("/", "__")


def download(repo_id, files, projector=None, meta=None, progress=None):
    """Download every file of a variant (plus an optional vision projector).

    Saves the model's info next to it for the Chat tab. Returns the path to
    load (first shard). `progress` (a progress.Progress) counts the bytes.
    """
    dest = repo_dir(repo_id)
    if meta:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for f in files:
        progress_mod.fetch(hf_hub_download, repo_id, f, dest, progress)
    if projector:
        progress_mod.fetch(hf_hub_download, repo_id, projector, dest, progress)
    return str((dest / sorted(files)[0]).resolve())


def _repo_root(model_path):
    """(folder holding a model's repo, repo id or None)."""
    p = Path(model_path).resolve()
    try:
        rel = p.relative_to(paths.MODELS.resolve())
    except ValueError:
        return p.parent, None
    if len(rel.parts) > 1:
        return paths.MODELS.resolve() / rel.parts[0], rel.parts[0].replace("__", "/")
    return p.parent, None


def find_projector(model_path):
    """The vision projector downloaded alongside a model, or None."""
    root, _ = _repo_root(model_path)
    hits = [q for q in root.rglob("*.gguf") if is_projector(q.name) and ".cache" not in q.parts]
    if not hits:
        return None
    return str(min(hits, key=lambda q: _projector_rank(q.name)))


def model_size(path):
    """Bytes on disk for a model, summing all shards of a split model."""
    p = Path(path)
    m = SHARD_RE.search(p.name)
    if not m:
        return p.stat().st_size if p.exists() else 0
    prefix = p.name[:m.start()]
    return sum(q.stat().st_size for q in p.parent.glob(f"{prefix}-*-of-{m.group(2)}.gguf"))


def cached_meta(model_path):
    """Model info saved at download time, or None."""
    root, _ = _repo_root(model_path)
    try:
        meta = json.loads((root / META_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if find_projector(model_path):
        meta["type"] = "vision"
    return meta


def local_meta(model_path):
    """Model info for a downloaded model: cached, or fetched once and cached."""
    meta = cached_meta(model_path)
    if meta:
        return meta
    root, repo_id = _repo_root(model_path)
    if not repo_id:
        return None
    try:
        meta = modelinfo.from_hf(_model_info(repo_id),
                                 has_projector=bool(find_projector(model_path)))
    except Exception:      # offline, renamed or deleted repo
        return None
    try:
        (root / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except OSError:
        pass
    return meta


def local_models():
    """[(label, path)] for every downloaded model, newest repo names sorted."""
    out = []
    if not paths.MODELS.exists():
        return out
    for p in sorted(paths.MODELS.rglob("*.gguf")):
        if ".cache" in p.parts or is_projector(p.name):
            continue
        m = SHARD_RE.search(p.name)
        if m and m.group(1) != "00001":          # list split models once
            continue
        rel = p.relative_to(paths.MODELS)
        repo = rel.parts[0].replace("__", "/") if len(rel.parts) > 1 else "(local)"
        size = model_size(p) / GIB
        vision = " 🖼" if find_projector(p) else ""
        meta = cached_meta(p)
        tile = modelinfo.LEVELS[meta["level"]][1] if meta else modelinfo.LEVELS["unknown"][1]
        out.append((f"{tile} {repo} · {p.name} ({size:.1f} GB){vision}", str(p.resolve())))
    return out
