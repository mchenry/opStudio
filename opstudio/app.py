"""The Gradio UI: a Chat tab and a Discover tab (search + download)."""
import gradio as gr

from . import catalog, chats, hardware, paths

GR_MAJOR = int(gr.__version__.split(".")[0])
CHATBOT_KW = {"type": "messages"} if GR_MAJOR < 6 else {}
DEFAULT_SYSTEM = "You are a helpful assistant."
THINK_TITLE = "💭 Thinking"


# ---------- message helpers ----------

def _get(m, key):
    return m.get(key) if isinstance(m, dict) else getattr(m, key, None)


def _text(content):
    """Chatbot content can be a string or (newer Gradio) a list of parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "".join(_text(c) for c in content)
    if isinstance(content, dict):
        return content.get("text") or ""
    return str(content)


def _plain(history):
    """History as plain JSON-able dicts."""
    out = []
    for m in history or []:
        d = {"role": _get(m, "role"), "content": _text(_get(m, "content"))}
        md = _get(m, "metadata")
        if md:
            d["metadata"] = dict(md)
        out.append(d)
    return out


def build_messages(system, history):
    """What the model sees: system prompt + turns, without displayed thinking."""
    msgs = [{"role": "system", "content": system}] if (system or "").strip() else []
    for m in history:
        if (m.get("metadata") or {}).get("title"):
            continue
        if m["role"] in ("user", "assistant"):
            msgs.append({"role": m["role"], "content": m["content"]})
    return msgs


def render_reply(ev):
    out = []
    if ev and ev["thinking"].strip():
        out.append({"role": "assistant", "content": ev["thinking"].strip(),
                    "metadata": {"title": THINK_TITLE,
                                 "status": "done" if ev["thinking_done"] else "pending"}})
    if ev and (ev["answer"] or not out):
        out.append({"role": "assistant", "content": ev["answer"]})
    return out


# ---------- the app ----------

def build_app(engine):
    gpu = hardware.detect_gpu()

    def fit_text(model_path, n_ctx):
        if not model_path:
            return ""
        need = hardware.estimate_need_gb(catalog.model_size(model_path), int(n_ctx))
        emoji, label = hardware.fit_badge(need, gpu)
        total = f" of {gpu.total_gb:.1f} GB" if gpu else ""
        return f"{emoji} Estimated need ≈ {need:.1f} GB{total} — {label}"

    with gr.Blocks(title="opStudio") as demo:
        gr.Markdown("# opStudio\nRun open models locally.")
        gr.Markdown(f"{hardware.gpu_summary(gpu)}  \n{engine.describe()}")
        chat_id = gr.State(None)
        variants = gr.State({})

        with gr.Tab("Chat"):
            with gr.Row():
                with gr.Column(scale=1, min_width=320):
                    model_dd = gr.Dropdown(label="Model", choices=catalog.local_models(),
                                           value=None, info="Download models on the Discover tab")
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
                        msg = gr.Textbox(placeholder="Type a message and press Enter",
                                         show_label=False, scale=8, autofocus=True)
                        send_btn = gr.Button("Send", variant="primary", scale=1)
                        stop_btn = gr.Button("Stop", scale=1)
                    stats_md = gr.Markdown()

        with gr.Tab("Discover"):
            gr.Markdown(
                "Search Hugging Face for **GGUF** models. Repos from `unsloth`, `bartowski`, "
                "`lmstudio-community` and the model makers themselves are reliable sources. "
                "**Q4_K_M** is the usual sweet spot; Q5/Q6/Q8 are higher quality but bigger, "
                "Q3/IQ quants are smaller but noticeably worse. Fit estimates use the "
                "context length set on the Chat tab.")
            with gr.Row():
                search_tb = gr.Textbox(label="Search", scale=5,
                                       placeholder="e.g. qwen3 8b, gemma-3 12b, llama 3.1 8b instruct")
                search_btn = gr.Button("Search", variant="primary", scale=1)
            results_dd = gr.Dropdown(label="Repositories (most downloaded first)", choices=[],
                                     value=None)
            files_md = gr.Markdown()
            variant_dd = gr.Dropdown(label="File / quantization", choices=[], value=None)
            download_btn = gr.Button("Download", variant="primary")
            download_md = gr.Markdown(f"Models are stored in `{paths.MODELS}`")

        # ----- chat tab handlers -----

        def refresh_models(current):
            choices = catalog.local_models()
            values = {v for _, v in choices}
            return gr.update(choices=choices, value=current if current in values else None)

        def do_load(model_path, n_ctx, n_gpu):
            if not model_path:
                raise gr.Error("Pick a model first (download one on the Discover tab).")
            yield "⏳ Loading… a large model can take a minute."
            try:
                engine.load(model_path, int(n_ctx), int(n_gpu))
            except Exception as e:   # show the reason (e.g. out of VRAM) in the UI
                yield f"❌ Load failed:\n\n```\n{e}\n```"
                return
            yield engine.status()

        def do_unload():
            engine.unload()
            return engine.status()

        def respond(user_msg, history, cid, sys_prompt, temp, tp, max_tok):
            history = _plain(history)
            if not (user_msg or "").strip():
                yield history, user_msg, cid, gr.update()
                return
            if not engine.loaded:
                gr.Warning("Load a model first.")
                yield history, user_msg, cid, gr.update()
                return
            cid = cid or chats.new_id()
            history.append({"role": "user", "content": user_msg})
            chats.save(cid, history, sys_prompt, engine.model_name)
            yield history, "", cid, "…"
            last = None
            try:
                for ev in engine.chat(build_messages(sys_prompt, history),
                                      float(temp), float(tp), int(max_tok)):
                    last = ev
                    yield history + render_reply(ev), "", cid, ev["stats"]
            except Exception as e:
                yield history + render_reply(last), "", cid, f"❌ {e}"
            chats.save(cid, history + render_reply(last), sys_prompt, engine.model_name)

        def new_chat():
            return [], None, ""

        def open_chat(cid):
            if not cid:
                return gr.update(), gr.update(), gr.update()
            d = chats.load(cid)
            return d.get("messages", []), cid, d.get("system", DEFAULT_SYSTEM)

        def delete_chat(cid):
            if cid:
                chats.delete(cid)
            return [], None, gr.update(choices=chats.choices(), value=None)

        refresh_btn.click(refresh_models, model_dd, model_dd)
        gr.on([model_dd.change, ctx.change], fit_text, [model_dd, ctx], fit_md)
        load_btn.click(do_load, [model_dd, ctx, ngl], status_md)
        unload_btn.click(do_unload, None, status_md)

        reply = gr.on([msg.submit, send_btn.click], respond,
                      [msg, chatbot, chat_id, system, temperature, top_p, max_tokens],
                      [chatbot, msg, chat_id, stats_md])
        reply.then(lambda: gr.update(choices=chats.choices()), None, saved_dd)
        stop_btn.click(None, None, None, cancels=[reply])

        new_btn.click(new_chat, None, [chatbot, chat_id, stats_md])
        saved_dd.input(open_chat, saved_dd, [chatbot, chat_id, system])
        delete_btn.click(delete_chat, chat_id, [chatbot, chat_id, saved_dd])

        # ----- discover tab handlers -----

        def do_search(query):
            try:
                hits = catalog.search(query)
            except Exception as e:
                raise gr.Error(f"Search failed: {e}")
            if not hits:
                return gr.update(choices=[], value=None), "No GGUF repos found."
            choices = [(f"{rid}  ·  {catalog.fmt_count(dl)} downloads  ·  ♥ {likes}", rid)
                       for rid, dl, likes in hits]
            return gr.update(choices=choices, value=hits[0][0]), ""

        def show_files(repo, n_ctx):
            if not repo:
                return "", gr.update(choices=[], value=None), {}
            try:
                vs = catalog.repo_variants(repo)
            except Exception as e:
                return f"❌ Couldn't list files: {e}", gr.update(choices=[], value=None), {}
            if not vs:
                return "No GGUF files in this repo.", gr.update(choices=[], value=None), {}
            rows = ["| File | Quant | Size | Fit |", "|---|---|---|---|"]
            choices, best = [], None
            for v in vs:
                need = hardware.estimate_need_gb(v.size, int(n_ctx))
                emoji, label = hardware.fit_badge(need, gpu)
                size = f"{v.size / hardware.GIB:.1f} GB"
                parts = f" ({len(v.files)} parts)" if len(v.files) > 1 else ""
                rows.append(f"| `{v.key}`{parts} | {v.quant} | {size} | {emoji} {label} |")
                choices.append((f"{v.quant} · {size} · {emoji} {v.key}", v.key))
                if v.quant == "Q4_K_M" or (best is None and emoji == "🟢"):
                    best = v.key
            return ("\n".join(rows),
                    gr.update(choices=choices, value=best or vs[0].key),
                    {v.key: v.files for v in vs})

        def do_download(repo, key, vmap, progress=gr.Progress(track_tqdm=True)):
            if not repo or not key:
                raise gr.Error("Pick a repository and a file first.")
            try:
                path = catalog.download(repo, vmap[key])
            except Exception as e:
                hint = ""
                if "gated" in str(e).lower() or "401" in str(e) or "403" in str(e):
                    hint = ("\n\nThis model is gated: accept its license on huggingface.co, "
                            "then set an `HF_TOKEN` environment variable and restart opStudio.")
                return f"❌ Download failed: {e}{hint}", gr.update()
            return (f"✅ Downloaded to `{path}` — it's selected on the Chat tab; press Load.",
                    gr.update(choices=catalog.local_models(), value=path))

        gr.on([search_btn.click, search_tb.submit], do_search, search_tb, [results_dd, files_md])
        results_dd.change(show_files, [results_dd, ctx], [files_md, variant_dd, variants])
        download_btn.click(do_download, [results_dd, variant_dd, variants],
                           [download_md, model_dd])

    return demo
