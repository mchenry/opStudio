"""The Gradio UI: a Chat tab and a Discover tab (search + download).

The conversation lives in a gr.State as plain turns (see chats.py); the
Chatbot only displays it. That keeps images and thinking intact no matter how
Gradio represents them in the Chatbot component.
"""
import base64
import io
import os
import threading
from pathlib import Path

import gradio as gr

from . import catalog, chats, hardware, modelinfo, paths

GR_MAJOR = int(gr.__version__.split(".")[0])
CHATBOT_KW = {"type": "messages"} if GR_MAJOR < 6 else {}
DEFAULT_SYSTEM = "You are a helpful assistant."
THINK_TITLE = "💭 Thinking"
IMAGE_MAX_SIDE = 1024     # downscale photos: big images cost thousands of tokens
EMPTY_INPUT = {"text": "", "files": []}
SAFETY_LEGEND = (
    "🛡 **Safety tile:** ✅ trusted source (the maker, or a well-known converter of the "
    "maker's original) · ⚠️ review (unknown uploader, community fine-tune, few downloads) · "
    "⛔ caution (safety training removed, or flagged by Hugging Face's scanner). It rates "
    "where a model came from, not a guarantee of how it behaves.")


# ---------- conversation helpers ----------

def encode_image(path):
    """An image file as a downscaled JPEG data URI for the model."""
    from PIL import Image          # installed with Gradio
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_messages(system, conv, vision):
    """What the model sees: system prompt + turns (images only if it can see)."""
    msgs = [{"role": "system", "content": system}] if (system or "").strip() else []
    for m in conv:
        if m["role"] == "user":
            images = [p for p in (m.get("images") or []) if Path(p).exists()] if vision else []
            if images:
                parts = [{"type": "image_url", "image_url": {"url": encode_image(p)}}
                         for p in images]
                parts.append({"type": "text", "text": m["content"] or "Describe this image."})
                msgs.append({"role": "user", "content": parts})
            else:
                msgs.append({"role": "user", "content": m["content"] or "(image omitted)"})
        elif m["role"] == "assistant":
            msgs.append({"role": "assistant", "content": m.get("content", "")})
    return msgs


def assistant_turn(ev):
    return {"role": "assistant", "content": ev["answer"], "thinking": ev["thinking"].strip(),
            "thinking_done": ev["thinking_done"]}


def to_display(conv):
    """Conversation turns -> Chatbot messages."""
    out = []
    for m in conv:
        if m["role"] == "user":
            for p in m.get("images") or []:
                out.append({"role": "user", "content": {"path": p}})
            if m.get("content"):
                out.append({"role": "user", "content": m["content"]})
        else:
            if m.get("thinking"):
                status = "done" if m.get("thinking_done", True) else "pending"
                out.append({"role": "assistant", "content": m["thinking"],
                            "metadata": {"title": THINK_TITLE, "status": status}})
            if m.get("content") or not m.get("thinking"):
                out.append({"role": "assistant", "content": m.get("content", "")})
    return out


# ---------- the app ----------

def build_app(engine):
    gpu = hardware.detect_gpu()

    def fit_text(model_path, n_ctx):
        if not model_path:
            return ""
        size = catalog.model_size(model_path)
        projector = catalog.find_projector(model_path)
        if projector:
            size += Path(projector).stat().st_size
        need = hardware.estimate_need_gb(size, int(n_ctx))
        emoji, label = hardware.fit_badge(need, gpu)
        total = f" of {gpu.total_gb:.1f} GB" if gpu else ""
        text = f"{emoji} Estimated need ≈ {need:.1f} GB{total} — {label}"
        if projector:
            text += f"\n\n🖼 Vision projector found (`{Path(projector).name}`): images will be enabled."
        return text

    with gr.Blocks(title="opStudio") as demo:
        with gr.Row(equal_height=True):
            gr.Markdown("# opStudio\nRun open models locally.")
            quit_btn = gr.Button("⏻ Quit opStudio", variant="stop", size="sm", scale=0,
                                 min_width=160)
        quit_md = gr.Markdown()
        gr.Markdown(f"{hardware.gpu_summary(gpu)}  \n{engine.describe()}")
        conv_state = gr.State([])
        chat_id = gr.State(None)
        repo_state = gr.State({})     # {"files": {variant key: [files]}, "meta": {...}}

        with gr.Tab("Chat"):
            with gr.Row():
                with gr.Column(scale=1, min_width=320):
                    model_dd = gr.Dropdown(label="Model", choices=catalog.local_models(),
                                           value=None,
                                           info="Download models on the Discover tab · 🖼 = can see images")
                    model_card = gr.HTML()
                    refresh_btn = gr.Button("↻ Refresh model list", size="sm")
                    ctx = gr.Slider(minimum=1024, maximum=65536, value=8192, step=1024,
                                    label="Context length (tokens)",
                                    info="More context = more VRAM")
                    ngl = gr.Slider(minimum=-1, maximum=100, value=-1, step=1,
                                    label="GPU layers (-1 = all)",
                                    info="Lower this if a model doesn't fit")
                    fit_md = gr.Markdown()
                    with gr.Row():
                        load_btn = gr.Button("Load", variant="primary")
                        unload_btn = gr.Button("Unload")
                    status_md = gr.Markdown(engine.status())
                    with gr.Accordion("Generation settings", open=False):
                        system = gr.Textbox(value=DEFAULT_SYSTEM, label="System prompt", lines=3)
                        temperature = gr.Slider(minimum=0, maximum=2, value=0.7, step=0.05,
                                                label="Temperature")
                        top_p = gr.Slider(minimum=0.05, maximum=1, value=0.95, step=0.05,
                                          label="Top-p")
                        max_tokens = gr.Slider(minimum=64, maximum=16384, value=2048, step=64,
                                               label="Max reply tokens")
                    with gr.Accordion("Saved chats", open=False):
                        saved_dd = gr.Dropdown(label="Open a saved chat", choices=chats.choices(),
                                               value=None)
                        with gr.Row():
                            new_btn = gr.Button("New chat")
                            delete_btn = gr.Button("Delete this chat", variant="stop")
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(label="Chat", height=620, **CHATBOT_KW)
                    with gr.Row():
                        msg = gr.MultimodalTextbox(
                            placeholder="Type a message and press Enter · attach or paste images "
                                        "with a 🖼 vision model",
                            file_types=["image"], file_count="multiple",
                            show_label=False, scale=9, autofocus=True)
                        stop_btn = gr.Button("Stop", scale=1)
                    stats_md = gr.Markdown()

        with gr.Tab("Discover"):
            gr.Markdown(
                "Search Hugging Face for **GGUF** models. Repos from `unsloth`, `bartowski`, "
                "`lmstudio-community` and the model makers themselves are reliable sources. "
                "**Q4_K_M** is the usual sweet spot; Q5/Q6/Q8 are higher quality but bigger, "
                "Q3/IQ quants are smaller but noticeably worse. Fit estimates use the "
                "context length set on the Chat tab.\n\n"
                "**Vision models** (e.g. Gemma 3, Qwen-VL, Mistral Small) come with an "
                "`mmproj` vision projector; download it with the model to chat about images.\n\n"
                + SAFETY_LEGEND)
            with gr.Row():
                search_tb = gr.Textbox(label="Search", scale=5,
                                       placeholder="e.g. qwen3 8b, gemma-3 12b, qwen2.5-vl 7b")
                search_btn = gr.Button("Search", variant="primary", scale=1)
            results_dd = gr.Dropdown(label="Repositories (most downloaded first)", choices=[],
                                     value=None)
            repo_card = gr.HTML()
            files_md = gr.Markdown()
            variant_dd = gr.Dropdown(label="File / quantization", choices=[], value=None)
            projector_dd = gr.Dropdown(label="🖼 Vision projector (enables image input)",
                                       choices=[], value=None, visible=False)
            download_btn = gr.Button("Download", variant="primary")
            download_md = gr.Markdown(f"Models are stored in `{paths.MODELS}`")

        # ----- chat tab handlers -----

        def refresh_models(current):
            choices = catalog.local_models()
            values = {v for _, v in choices}
            return gr.update(choices=choices, value=current if current in values else None)

        def show_model_card(model_path):
            if not model_path:
                return ""
            return modelinfo.card_html(catalog.local_meta(model_path),
                                       title=Path(model_path).name)

        def do_load(model_path, n_ctx, n_gpu):
            if not model_path:
                raise gr.Error("Pick a model first (download one on the Discover tab).")
            yield "⏳ Loading… a large model can take a minute."
            try:
                engine.load(model_path, int(n_ctx), int(n_gpu),
                            catalog.find_projector(model_path))
            except Exception as e:   # show the reason (e.g. out of VRAM) in the UI
                yield f"❌ Load failed:\n\n```\n{e}\n```"
                return
            yield engine.status()

        def do_unload():
            engine.unload()
            return engine.status()

        def respond(mm, conv, cid, sys_prompt, temp, tp, max_tok):
            """Outputs: chatbot, msg, conv_state, chat_id, stats."""
            mm = mm or {}
            text = (mm.get("text") or "").strip()
            files = list(mm.get("files") or [])
            conv = list(conv or [])
            unchanged = (to_display(conv), gr.update(), conv, cid, gr.update())
            if not text and not files:
                yield unchanged
                return
            if not engine.loaded:
                gr.Warning("Load a model first.")
                yield unchanged
                return
            if files and not engine.vision:
                gr.Warning("This model can't see images — load a 🖼 model downloaded with its "
                           "vision projector. Sending the text only.")
                files = []
                if not text:
                    yield unchanged
                    return
            cid = cid or chats.new_id()
            conv.append({"role": "user", "content": text,
                         "images": chats.store_images(cid, files)})
            chats.save(cid, conv, sys_prompt, engine.model_name)
            yield to_display(conv), EMPTY_INPUT, conv, cid, "…"

            current = conv
            try:
                messages = build_messages(sys_prompt, conv, engine.vision)
                for ev in engine.chat(messages, float(temp), float(tp), int(max_tok)):
                    current = conv + [assistant_turn(ev)]
                    yield to_display(current), gr.update(), current, cid, ev["stats"]
            except Exception as e:
                yield to_display(current), gr.update(), current, cid, f"❌ {e}"
            chats.save(cid, current, sys_prompt, engine.model_name)

        def new_chat():
            return [], [], None, ""

        def open_chat(cid):
            if not cid:
                return gr.update(), gr.update(), gr.update(), gr.update()
            d = chats.load(cid)
            conv = d["messages"]
            return to_display(conv), conv, cid, d.get("system", DEFAULT_SYSTEM)

        def delete_chat(cid):
            if cid:
                chats.delete(cid)
            return [], [], None, gr.update(choices=chats.choices(), value=None)

        def do_quit():
            """Stop the model and the app (there may be no console to close)."""
            engine.unload()
            threading.Timer(1.0, lambda: os._exit(0)).start()   # let this reply reach the page
            return "**opStudio has stopped.** You can close this browser tab."

        quit_btn.click(do_quit, None, quit_md)
        refresh_btn.click(refresh_models, model_dd, model_dd)
        gr.on([model_dd.change, ctx.change], fit_text, [model_dd, ctx], fit_md)
        model_dd.change(show_model_card, model_dd, model_card)
        load_btn.click(do_load, [model_dd, ctx, ngl], status_md)
        unload_btn.click(do_unload, None, status_md)

        reply = msg.submit(respond,
                           [msg, conv_state, chat_id, system, temperature, top_p, max_tokens],
                           [chatbot, msg, conv_state, chat_id, stats_md])
        reply.then(lambda: gr.update(choices=chats.choices()), None, saved_dd)
        stop_btn.click(None, None, None, cancels=[reply])

        new_btn.click(new_chat, None, [chatbot, conv_state, chat_id, stats_md])
        saved_dd.input(open_chat, saved_dd, [chatbot, conv_state, chat_id, system])
        delete_btn.click(delete_chat, chat_id, [chatbot, conv_state, chat_id, saved_dd])

        # ----- discover tab handlers -----

        def do_search(query):
            try:
                hits = catalog.search(query)
            except Exception as e:
                raise gr.Error(f"Search failed: {e}")
            if not hits:
                return gr.update(choices=[], value=None), "No GGUF repos found."
            choices = [(f"{modelinfo.short_label(h['meta'])}  ·  {h['id']}  ·  "
                        f"{catalog.fmt_count(h['downloads'])} downloads", h["id"])
                       for h in hits]
            return gr.update(choices=choices, value=hits[0]["id"]), ""

        def show_files(repo, n_ctx):
            """Outputs: repo card, files table, variant dropdown, repo state, projector dropdown."""
            no_projector = gr.update(choices=[], value=None, visible=False)
            no_variants = gr.update(choices=[], value=None)
            if not repo:
                return "", "", no_variants, {}, no_projector
            try:
                vs, projectors, meta = catalog.repo_details(repo)
            except Exception as e:
                return "", f"❌ Couldn't list files: {e}", no_variants, {}, no_projector
            card = modelinfo.card_html(meta)
            if not vs:
                return card, "No GGUF files in this repo.", no_variants, {}, no_projector
            proj_size = projectors[0][1] if projectors else 0
            rows = ["| File | Quant | Size | Fit |", "|---|---|---|---|"]
            choices, best = [], None
            for v in vs:
                need = hardware.estimate_need_gb(v.size + proj_size, int(n_ctx))
                emoji, label = hardware.fit_badge(need, gpu)
                size = f"{v.size / hardware.GIB:.1f} GB"
                parts = f" ({len(v.files)} parts)" if len(v.files) > 1 else ""
                rows.append(f"| `{v.key}`{parts} | {v.quant} | {size} | {emoji} {label} |")
                choices.append((f"{v.quant} · {size} · {emoji} {v.key}", v.key))
                if v.quant == "Q4_K_M" or (best is None and emoji == "🟢"):
                    best = v.key
            table = "\n".join(rows)
            if projectors:
                table += ("\n\n🖼 **Vision model** — this repo has a vision projector. Keep it "
                          "selected below to chat about images (fit estimates include it).")
                proj_update = gr.update(
                    choices=[("None (text only)", "")] +
                            [(f"{name} · {size / hardware.GIB:.2f} GB", name)
                             for name, size in projectors],
                    value=projectors[0][0], visible=True)
            else:
                proj_update = no_projector
            return (card, table, gr.update(choices=choices, value=best or vs[0].key),
                    {"files": {v.key: v.files for v in vs}, "meta": meta}, proj_update)

        def do_download(repo, key, rstate, projector, progress=gr.Progress(track_tqdm=True)):
            if not repo or not key or key not in (rstate or {}).get("files", {}):
                raise gr.Error("Pick a repository and a file first.")
            try:
                path = catalog.download(repo, rstate["files"][key], projector or None,
                                        rstate.get("meta"))
            except Exception as e:
                hint = ""
                if "gated" in str(e).lower() or "401" in str(e) or "403" in str(e):
                    hint = ("\n\nThis model is gated: accept its license on huggingface.co, "
                            "then set an `HF_TOKEN` environment variable and restart opStudio.")
                return f"❌ Download failed: {e}{hint}", gr.update()
            extra = " with its vision projector (🖼 images enabled)" if projector else ""
            return (f"✅ Downloaded to `{path}`{extra} — it's selected on the Chat tab; "
                    "press Load.",
                    gr.update(choices=catalog.local_models(), value=path))

        gr.on([search_btn.click, search_tb.submit], do_search, search_tb, [results_dd, files_md])
        results_dd.change(show_files, [results_dd, ctx],
                          [repo_card, files_md, variant_dd, repo_state, projector_dd])
        download_btn.click(do_download, [results_dd, variant_dd, repo_state, projector_dd],
                           [download_md, model_dd])

    return demo
