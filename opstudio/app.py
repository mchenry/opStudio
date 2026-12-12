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
SELECTED_ROW_STYLE = "background-color: rgba(99,102,241,0.28); font-weight: 600"
REPO_HEADERS = ["Safety", "Repository", "Type", "Made by", "Params",
                "Fit on your GPU (Q4_K_M)", "Downloads", "♥"]
FILE_HEADERS = ["Quant", "Size", "Fit on your GPU", "File"]
REPO_ID_COL, FILE_KEY_COL = 1, 3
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
            trusted_cb = gr.Checkbox(value=True, label="Show only ✅ trusted sources "
                                     "(the model's maker, or a well-known converter of the original)")
            search_md = gr.Markdown()
            repo_table = gr.Dataframe(
                headers=REPO_HEADERS, datatype=["str"] * len(REPO_HEADERS),
                interactive=False, wrap=True, visible=False,
                label="Repositories, most downloaded first: click a row to see its files")
            repo_card = gr.HTML()
            files_md = gr.Markdown()
            files_table = gr.Dataframe(
                headers=FILE_HEADERS, datatype=["str"] * len(FILE_HEADERS),
                interactive=False, wrap=True, visible=False,
                label="Files: click a row to choose which one to download")
            projector_cb = gr.Checkbox(value=True, visible=False)
            selected_md = gr.Markdown()
            download_btn = gr.Button("Download", variant="primary", interactive=False)
            download_md = gr.Markdown(f"Models are stored in `{paths.MODELS}`")
            search_state = gr.State([])    # search hits shown, in table order
            all_hits = gr.State([])        # every hit, before the trusted-only filter
            selected_key = gr.State(None)  # chosen file (variant key)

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

        def _clicked(evt, keys, col):
            """The key of the clicked row (robust to the table being re-sorted)."""
            row = getattr(evt, "row_value", None)
            if row and len(row) > col and row[col] in keys:
                return row[col]
            idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            return keys[idx] if isinstance(idx, int) and 0 <= idx < len(keys) else None

        def _styled(rows, headers, selected_row):
            """Rows as a table value, with the whole selected row highlighted."""
            import pandas as pd            # installed with Gradio
            df = pd.DataFrame(rows, columns=headers)
            if selected_row is None:
                return df
            return df.style.apply(
                lambda r: [SELECTED_ROW_STYLE if r.name == selected_row else ""] * len(r), axis=1)

        def _repo_table(hits, n_ctx, selected=None):
            rows, sel = [], None
            for i, h in enumerate(hits):
                m = h["meta"]
                label, emoji, _ = modelinfo.LEVELS[m["level"]]
                maker = m["maker"] + ("?" if m.get("maker_guessed") else "")
                if h.get("params"):
                    size = hardware.estimate_q4_bytes(h["params"], vision=m["type"] == "vision")
                    need = hardware.estimate_need_gb(size, int(n_ctx))
                    fit = f"{hardware.fit_short(need, gpu)} · ~{size / hardware.GIB:.1f} GB"
                else:
                    fit = "❔ open to check"
                rows.append([f"{emoji} {label}", h["id"], modelinfo.type_label(m["type"]),
                             maker, catalog.fmt_params(h.get("params")), fit,
                             catalog.fmt_count(h["downloads"]), str(h["likes"])])
                if h["id"] == selected:
                    sel = i
            return _styled(rows, REPO_HEADERS, sel)

        def _file_rows(rstate, n_ctx):
            proj = rstate.get("projector")
            extra = proj[1] if proj else 0
            rows = []
            for key in rstate["order"]:
                size, parts, quant = rstate["sizes"][key], len(rstate["files"][key]), rstate["quants"][key]
                need = hardware.estimate_need_gb(size + extra, int(n_ctx))
                emoji, label = hardware.fit_badge(need, gpu)
                size_txt = f"{size / hardware.GIB:.1f} GB" + (f" ({parts} parts)" if parts > 1 else "")
                rows.append([quant, size_txt, f"{emoji} {label}", key])
            return rows

        def _file_table(rstate, n_ctx, key):
            order = rstate["order"]
            return _styled(_file_rows(rstate, n_ctx), FILE_HEADERS,
                           order.index(key) if key in order else None)

        def _selection(rstate, key, n_ctx):
            """Outputs for a chosen file: selected text, download button."""
            if not key:
                return "", gr.update(value="Download", interactive=False)
            row = next(r for r in _file_rows(rstate, n_ctx) if r[FILE_KEY_COL] == key)
            return (f"**Selected:** `{key}` · {row[0]} · {row[1]} · {row[2]}",
                    gr.update(value=f"⬇ Download {row[0]} ({row[1].split(' (')[0]})",
                              interactive=True))

        def _filtered(hits, only_trusted, n_ctx, selected=None):
            """Outputs: message, repo table, shown hits."""
            shown = [h for h in hits if h["meta"]["level"] == "trusted"] if only_trusted else hits
            hidden = len(hits) - len(shown)
            note = f"{len(shown)} repositories shown"
            if hidden:
                note += f" ({hidden} hidden: not from a trusted source)"
            if not shown:
                return (note + ". Untick “Show only trusted sources” to see them.",
                        gr.update(visible=False), [])
            note += (". The fit column estimates the **Q4_K_M** file from the parameter "
                     "count; open a repo for exact sizes.")
            return note, gr.update(value=_repo_table(shown, n_ctx, selected), visible=True), shown

        def on_trusted_toggle(hits, only_trusted, n_ctx, rstate):
            if not hits:
                return gr.update(), gr.update(), gr.update()
            return _filtered(hits, only_trusted, n_ctx, (rstate or {}).get("repo"))

        def do_search(query, n_ctx, only_trusted):
            """Outputs: message, repo table, shown hits, all hits, then the file area."""
            cleared = ("", "", gr.update(value=None, visible=False),   # card, message, table
                       gr.update(visible=False), {}, None, "",             # projector, state, key, text
                       gr.update(value="Download", interactive=False))
            try:
                hits = catalog.search(query, limit=50)
            except Exception as e:
                return (f"❌ Search failed: {e}", gr.update(visible=False), [], []) + cleared
            if not hits:
                return ("No GGUF repos found — try fewer or different words.",
                        gr.update(visible=False), [], []) + cleared
            return _filtered(hits, only_trusted, n_ctx) + (hits,) + cleared

        def on_repo_select(hits, n_ctx, evt: gr.SelectData):
            """Outputs: repo table, then the file area (card, files message, files table,
            projector box, repo state, selected key, selected text, download button)."""
            repo = _clicked(evt, [h["id"] for h in hits], REPO_ID_COL)
            nothing = ("", "", gr.update(value=None, visible=False), gr.update(visible=False),
                       {}, None, "", gr.update(value="Download", interactive=False))
            if not repo:
                return (gr.update(),) + nothing
            table = _repo_table(hits, n_ctx, selected=repo)
            try:
                vs, projectors, meta = catalog.repo_details(repo)
            except Exception as e:
                return (table, "", f"❌ Couldn't list files of `{repo}`: {e}") + nothing[2:]
            card = modelinfo.card_html(meta)
            if not vs:
                return (table, card, "No GGUF files in this repo.") + nothing[2:]
            rstate = {"repo": repo, "meta": meta, "order": [v.key for v in vs],
                      "files": {v.key: v.files for v in vs},
                      "sizes": {v.key: v.size for v in vs},
                      "quants": {v.key: v.quant for v in vs},
                      "projector": list(projectors[0]) if projectors else None}
            rows = _file_rows(rstate, n_ctx)
            best = next((r[FILE_KEY_COL] for r in rows if r[0] == "Q4_K_M"), None) or \
                next((r[FILE_KEY_COL] for r in rows if r[2].startswith("🟢")), rows[0][FILE_KEY_COL])
            if projectors:
                name, size = projectors[0]
                proj = gr.update(visible=True, value=True,
                                 label=f"🖼 Also download the vision projector ({name}, "
                                       f"{size / hardware.GIB:.2f} GB): needed to chat about images")
            else:
                proj = gr.update(visible=False, value=False)
            sel_text, btn = _selection(rstate, best, n_ctx)
            return (table, card, f"**{repo}**: {len(rows)} files",
                    gr.update(value=_file_table(rstate, n_ctx, best), visible=True),
                    proj, rstate, best, sel_text, btn)

        def on_file_select(rstate, n_ctx, evt: gr.SelectData):
            """Outputs: files table, selected key, selected text, download button."""
            key = _clicked(evt, (rstate or {}).get("order", []), FILE_KEY_COL)
            if not key:
                return gr.update(), gr.update(), gr.update(), gr.update()
            sel_text, btn = _selection(rstate, key, n_ctx)
            return gr.update(value=_file_table(rstate, n_ctx, key)), key, sel_text, btn

        def on_ctx_change(hits, rstate, key, n_ctx):
            """Re-rate fit in both tables when the context length changes."""
            repo_upd = (gr.update(value=_repo_table(hits, n_ctx, (rstate or {}).get("repo")))
                        if hits else gr.update())
            if not rstate:
                return repo_upd, gr.update(), gr.update(), gr.update()
            sel_text, btn = _selection(rstate, key, n_ctx)
            return repo_upd, gr.update(value=_file_table(rstate, n_ctx, key)), sel_text, btn

        def do_download(rstate, key, with_projector, progress=gr.Progress(track_tqdm=True)):
            if not rstate or key not in rstate.get("files", {}):
                raise gr.Error("Pick a repository and a file first.")
            repo = rstate["repo"]
            projector = rstate["projector"][0] if with_projector and rstate.get("projector") else None
            try:
                path = catalog.download(repo, rstate["files"][key], projector, rstate.get("meta"))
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

        file_area = [repo_card, files_md, files_table, projector_cb, repo_state,
                     selected_key, selected_md, download_btn]
        gr.on([search_btn.click, search_tb.submit], do_search, [search_tb, ctx, trusted_cb],
              [search_md, repo_table, search_state, all_hits] + file_area)
        trusted_cb.change(on_trusted_toggle, [all_hits, trusted_cb, ctx, repo_state],
                          [search_md, repo_table, search_state])
        repo_table.select(on_repo_select, [search_state, ctx], [repo_table] + file_area)
        files_table.select(on_file_select, [repo_state, ctx],
                           [files_table, selected_key, selected_md, download_btn])
        ctx.change(on_ctx_change, [search_state, repo_state, selected_key, ctx],
                   [repo_table, files_table, selected_md, download_btn])
        download_btn.click(do_download, [repo_state, selected_key, projector_cb],
                           [download_md, model_dd])

    return demo
