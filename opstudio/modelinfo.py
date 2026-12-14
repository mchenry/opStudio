"""Who made a model, what kind of model it is, and a safety rating.

Everything here is derived from Hugging Face metadata (tags, pipeline type,
uploader, downloads, license, security scan) plus the curated lists below,
which you can edit. The rating is a guide to where a model came from, not a
guarantee about how it behaves.
"""
import html

# Organisations that create models: Hugging Face account -> display name.
MAKERS = {
    "Qwen": "Qwen (Alibaba)",
    "google": "Google",
    "meta-llama": "Meta",
    "mistralai": "Mistral AI",
    "microsoft": "Microsoft",
    "deepseek-ai": "DeepSeek",
    "openai": "OpenAI",
    "ibm-granite": "IBM",
    "nvidia": "NVIDIA",
    "HuggingFaceTB": "Hugging Face",
    "allenai": "Ai2",
    "tiiuae": "TII (Falcon)",
    "zai-org": "Z.ai (GLM)",
    "THUDM": "Zhipu AI (GLM)",
    "moonshotai": "Moonshot AI (Kimi)",
    "MiniMaxAI": "MiniMax",
    "openbmb": "OpenBMB (MiniCPM)",
    "CohereLabs": "Cohere",
    "CohereForAI": "Cohere",
    "LiquidAI": "Liquid AI",
    "black-forest-labs": "Black Forest Labs",
    "stabilityai": "Stability AI",
    "apple": "Apple",
    "ServiceNow-AI": "ServiceNow",
    "internlm": "Shanghai AI Lab (InternLM)",
    "baidu": "Baidu (ERNIE)",
    "tencent": "Tencent",
    "ByteDance-Seed": "ByteDance",
    "swiss-ai": "Swiss AI (Apertus)",
    "jinaai": "Jina AI",
    "nomic-ai": "Nomic AI",
    "BAAI": "BAAI",
    "mixedbread-ai": "Mixedbread",
    "Alibaba-NLP": "Alibaba",
    "Wan-AI": "Wan (Alibaba)",
}

# Well-known publishers of GGUF conversions of other people's models.
TRUSTED_CONVERTERS = {
    "unsloth", "bartowski", "lmstudio-community", "ggml-org", "mradermacher",
    "TheBloke", "QuantFactory", "MaziyarPanahi", "second-state",
    "QuantStack", "city96",          # image-model GGUFs (FLUX, Qwen-Image, Wan)
}

# Fallback when a repo doesn't list its base model: name keyword -> maker account.
NAME_HINTS = [
    ("qwen", "Qwen"), ("qwq", "Qwen"), ("gemma", "google"), ("gpt-oss", "openai"),
    ("deepseek", "deepseek-ai"), ("magistral", "mistralai"), ("ministral", "mistralai"),
    ("devstral", "mistralai"), ("codestral", "mistralai"), ("mistral", "mistralai"),
    ("phi-", "microsoft"), ("granite", "ibm-granite"), ("nemotron", "nvidia"),
    ("smollm", "HuggingFaceTB"), ("olmo", "allenai"), ("falcon", "tiiuae"),
    ("glm", "zai-org"), ("minicpm", "openbmb"), ("kimi", "moonshotai"),
    ("flux", "black-forest-labs"), ("llama", "meta-llama"),
]

# Names that mean safety training was removed or the model is tuned for unsafe use.
RED_FLAGS = ["abliterated", "uncensored", "decensored", "unfiltered", "jailbreak",
             "nsfw", "erotic", "lewd"]

# Model types: (key, label, can opStudio run it?)
TYPES = {
    "text": ("Text", True),
    "vision": ("Vision (reads images)", True),
    "image-gen": ("Image generation", False),
    "image-edit": ("Image editing", False),
    "video-gen": ("Video generation", False),
    "embedding": ("Embeddings", False),
    "speech-in": ("Speech to text", False),
    "speech-out": ("Text to speech", False),
    "other": ("Other", False),
}
PIPELINE_TYPES = {
    "text-generation": "text", "text2text-generation": "text", "conversational": "text",
    "image-text-to-text": "vision", "visual-question-answering": "vision",
    "image-to-text": "vision", "video-text-to-text": "vision",
    "text-to-image": "image-gen", "image-to-image": "image-edit",
    "text-to-video": "video-gen", "image-to-video": "video-gen",
    "feature-extraction": "embedding", "sentence-similarity": "embedding",
    "automatic-speech-recognition": "speech-in", "text-to-speech": "speech-out",
}

LEVELS = {   # key -> (short label, emoji used in dropdown labels, colour)
    "trusted": ("Trusted source", "✅", "34,197,94"),
    "review": ("Review", "⚠️", "234,179,8"),
    "caution": ("Caution", "⛔", "239,68,68"),
    "unknown": ("Unknown", "❔", "148,163,184"),
}


def _base_model(tags, card_base=None):
    """(base_repo, relation) from tags like 'base_model:quantized:Qwen/Qwen3-8B'."""
    relation, base = None, None
    for t in tags or []:
        parts = t.split(":")
        if parts[0] != "base_model":
            continue
        if len(parts) == 3:
            relation, base = parts[1], parts[2]
        elif len(parts) == 2 and base is None:
            base = parts[1]
    if base is None and card_base:
        base = card_base[0] if isinstance(card_base, list) and card_base else card_base
        base = base if isinstance(base, str) else None
    return base, relation


def _license(tags, card_license=None):
    for t in tags or []:
        if t.startswith("license:"):
            return t.split(":", 1)[1]
    return card_license if isinstance(card_license, str) else None


def _guess_maker_org(repo_id):
    name = repo_id.split("/")[-1].lower()
    for hint, org in NAME_HINTS:
        if hint in name:
            return org
    return None


def model_type(repo_id, pipeline_tag=None, has_projector=False):
    if has_projector:
        return "vision"
    t = PIPELINE_TYPES.get(pipeline_tag or "")
    if t:
        return t
    name = repo_id.lower()
    if any(k in name for k in ("wan2.", "wan-2.", "wan_2.", "-t2v-", "-i2v-", "-ti2v-")):
        return "video-gen"
    if "kontext" in name or "image-edit" in name or "-edit-" in name:
        return "image-edit"
    if any(k in name for k in ("flux", "sdxl", "stable-diffusion", "qwen-image", "qwen_image",
                               "z-image", "z_image")):
        return "image-gen"
    if any(k in name for k in ("-vl", "vision", "llava", "pixtral")):
        return "vision"
    if "embed" in name:
        return "embedding"
    if "whisper" in name:
        return "speech-in"
    return "text"


def describe(repo_id, tags=None, pipeline_tag=None, downloads=None, likes=None,
             card_base=None, card_license=None, gated=None, security=None,
             has_projector=False):
    """A dict describing the model's origin, type and safety rating."""
    tags = tags or []
    uploader = repo_id.split("/")[0]
    base, relation = _base_model(tags, card_base)
    base_org = base.split("/")[0] if base else None

    maker_org = (base_org if base_org in MAKERS else
                 uploader if uploader in MAKERS else None)
    guessed = False
    if maker_org is None:
        maker_org, guessed = _guess_maker_org(repo_id), True
    maker = MAKERS.get(maker_org, maker_org) if maker_org else "Unknown"
    guessed = guessed and maker_org is not None
    kind = model_type(repo_id, pipeline_tag, has_projector)
    license_ = _license(tags, card_license)

    good, warn, bad = [], [], []
    official = uploader in MAKERS
    if official:
        good.append(f"Published by the model's maker ({MAKERS[uploader]})")
    elif uploader in TRUSTED_CONVERTERS:
        good.append(f"Packaged by {uploader}, a well-known GGUF publisher")
    else:
        warn.append(f"Uploaded by {uploader}, not a known publisher")

    if base:
        if base_org in MAKERS and relation in (None, "quantized"):
            if not official:
                good.append(f"Straight conversion of the original {base}")
        elif base_org in MAKERS:
            warn.append(f"A {relation} of {base} — behaviour may differ from the original")
        else:
            warn.append(f"Based on {base}, a community version rather than the maker's original")
    elif not official:
        warn.append("No base model listed, so its origin can't be checked")

    hits = []      # (red-flag word, where it was found)
    for f in RED_FLAGS:
        if f in repo_id.lower():
            hits.append((f, "its name"))
        elif base and f in base.lower():
            hits.append((f, f"its base model {base}"))
        else:
            tag = next((t for t in tags if f in t.lower()), None)
            if tag:
                hits.append((f, f'its Hugging Face tag "{tag}"'))
    if hits:
        where = "; ".join(f'"{f}" in {w}' for f, w in hits)
        text = (f"Safety training removed or weakened ({where}): it may produce harmful "
                "content the original would refuse")
        if all(w.startswith("its Hugging Face tag") for _, w in hits):
            text += (". Only a tag says so, which can be a false alarm: check the model "
                     "card on huggingface.co")
        bad.append(text)

    if downloads is not None and downloads < 1000 and not official:
        warn.append(f"Few downloads ({downloads}), so few people have tried it")

    issues = security.get("filesWithIssues") if isinstance(security, dict) else None
    if issues:
        names = ([i.get("path") for i in issues if isinstance(i, dict) and i.get("path")]
                 if isinstance(issues, list) else [])
        which = ""
        if names:
            which = ": " + ", ".join(names[:3]) + (
                f" and {len(names) - 3} more" if len(names) > 3 else "")
        bad.append(f"Hugging Face's security scanner flagged files in this repo{which}. "
                   "Look at them on huggingface.co before downloading")
    elif isinstance(security, dict) and security.get("scansDone"):
        good.append("Hugging Face security scan found no issues")

    notes = []
    if license_:
        low = license_.lower()
        if "nc" in low.split("-") or "non-commercial" in low:
            notes.append(f"License {license_}: non-commercial use only")
        elif low in ("other", "unknown"):
            notes.append("Custom license — read the model card before using it")
        else:
            notes.append(f"License: {license_}")
    if gated:
        notes.append("Gated: accept the license on huggingface.co and set HF_TOKEN")

    level = "caution" if bad else "review" if warn else "trusted"
    return {"repo": repo_id, "maker": maker, "maker_guessed": guessed,
            "uploader": uploader, "base": base,
            "type": kind, "license": license_, "downloads": downloads, "likes": likes,
            "level": level, "good": good, "warn": warn, "bad": bad, "notes": notes}


def from_hf(info, has_projector=False, security=None):
    """describe() from a huggingface_hub ModelInfo (search result or model_info)."""
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
    get = card.get if hasattr(card, "get") else (lambda k, d=None: getattr(card, k, d))
    return describe(info.id, tags=getattr(info, "tags", None),
                    pipeline_tag=getattr(info, "pipeline_tag", None),
                    downloads=getattr(info, "downloads", None),
                    likes=getattr(info, "likes", None),
                    card_base=get("base_model"), card_license=get("license"),
                    gated=getattr(info, "gated", None),
                    security=security if security is not None else
                    getattr(info, "security_repo_status", None),
                    has_projector=has_projector)


def type_label(kind):
    return TYPES.get(kind, TYPES["other"])[0]


def short_label(meta):
    """One-line summary for dropdowns: '✅ Text · Qwen (Alibaba)'."""
    if not meta:
        return LEVELS["unknown"][1]
    maker = meta["maker"] + ("?" if meta.get("maker_guessed") else "")
    return f"{LEVELS[meta['level']][1]} {type_label(meta['type'])} · {maker}"


# ---------- HTML card ----------

def _chip(text, rgb):
    return (f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
            f'font-size:0.85em;font-weight:600;background:rgba({rgb},0.15);'
            f'border:1px solid rgba({rgb},0.6)">{html.escape(text)}</span>')


def card_html(meta, title=None):
    """A small info card: name, safety tile, type chip, origin, reasons."""
    if not meta:
        return ('<div style="padding:8px 0;opacity:0.7">No information about this model '
                '(not downloaded through opStudio, or Hugging Face was unreachable).</div>')
    label, _, rgb = LEVELS[meta["level"]]
    kind_label, runnable = TYPES.get(meta["type"], TYPES["other"])
    if meta["type"] in ("image-gen", "image-edit"):
        from .imagekits import kit_for          # here: keeps modelinfo import-light
        kit = kit_for(meta.get("repo"), meta.get("base"))
        if kit:
            runnable, kind_label = True, f"{kind_label} · {kit.name} · Image tab"
    if meta["type"] == "video-gen":
        from .videokits import for_repo
        vkit = for_repo(meta.get("repo")) or for_repo(meta.get("base"))
        if vkit:
            runnable, kind_label = True, f"{kind_label} · {vkit.name} · Video tab"
    kind_chip = _chip(kind_label, "99,102,241")
    if not runnable:
        kind_chip += " " + _chip("opStudio can't run this type yet", "148,163,184")
    name = html.escape(title or meta["repo"])
    if meta.get("maker_guessed"):
        origin = (f"Probably derived from a <b>{html.escape(meta['maker'])}</b> model "
                  "(guessed from its name)")
    else:
        origin = f"Made by <b>{html.escape(meta['maker'])}</b>"
    if meta["uploader"] and MAKERS.get(meta["uploader"]) != meta["maker"]:
        origin += f" · packaged by <b>{html.escape(meta['uploader'])}</b>"
    if meta.get("downloads") is not None:
        origin += f" · {meta['downloads']:,} downloads"
    items = ([("!", r) for r in meta["warn"]] + [("✓", r) for r in meta["good"]] +
             [("ℹ", r) for r in meta["notes"]])
    lis = "".join(f'<li style="margin:2px 0"><b>{m}</b> {html.escape(r)}</li>' for m, r in items)
    why = ""
    if meta["bad"]:      # the reasons for ⛔ Caution, up top where they can't be missed
        reasons = "".join(f'<li class="ops-why" style="margin:2px 0">{html.escape(r)}</li>'
                          for r in meta["bad"])
        why = (f'<div style="background:rgba(239,68,68,0.12);border-left:4px solid '
               f'rgb(239,68,68);border-radius:6px;padding:6px 10px;margin:6px 0">'
               f'<b>⛔ Why it\'s rated Caution</b>'
               f'<ul style="margin:4px 0 0 0;padding-left:18px;font-size:0.92em">{reasons}</ul>'
               f'</div>')
    return (
        f'<div style="border:1px solid rgba(128,128,128,0.35);border-radius:10px;'
        f'padding:10px 14px;margin:4px 0">'
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px">'
        f'<span style="font-weight:600">{name}</span>'
        f'{_chip("🛡 " + label, rgb)} {kind_chip}</div>'
        f'{why}'
        f'<div style="font-size:0.92em;margin-bottom:4px">{origin}</div>'
        f'<ul style="margin:4px 0 0 0;padding-left:18px;font-size:0.9em;list-style:none">'
        f'{lis}</ul></div>')
