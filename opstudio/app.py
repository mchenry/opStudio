"""The Gradio UI: a Chat tab and a Discover tab (search + download).

The conversation lives in its file as plain turns (see chats.py); the Chatbot only
displays it. That keeps images and thinking intact no matter how Gradio represents
them in the Chatbot component. The page keeps just the chat's id, so a page that lost
its connection, or was reloaded, can pick the chat up again. Replies, pictures and
videos run as jobs (see jobs.py) that go on when the page is gone.
"""
import base64
import html
import io
import os
import threading
import time
from pathlib import Path

import gradio as gr

from . import (catalog, chats, fetch_sd, hardware, imagegen, imagekits, jobs, library, modelinfo,
               paths, version)
from . import tray, videogen, videokits, videotab
from . import progress as progress_mod

GR_MAJOR = int(gr.__version__.split(".")[0])
CHATBOT_KW = {"type": "messages"} if GR_MAJOR < 6 else {}
DEFAULT_SYSTEM = "You are a helpful assistant."
THINK_TITLE = "💭 Thinking"
IMAGE_MAX_SIDE = 1024     # downscale photos: big images cost thousands of tokens
EMPTY_INPUT = {"text": "", "files": []}
WAITING = "…"
UNFINISHED = (WAITING, "generating…")     # the stats line while a reply is written
# The Discover results: a plain HTML table (Gradio's Dataframe always scrolls), full
# width, every row shown, long names wrapped inside their cells.
CSS = """
#ops-repo-table table.ops-table { width: 100%; table-layout: fixed; border-collapse: collapse;
  margin: 0; font-size: var(--text-sm); border: none !important; border-radius: 0; }
#ops-repo-table .ops-table caption { caption-side: top; text-align: left;
  padding: 0 0 6px; color: var(--body-text-color-subdued); }
#ops-repo-table .ops-table th, #ops-repo-table .ops-table td { padding: 5px 6px;
  text-align: left; vertical-align: top; overflow-wrap: anywhere;
  border: none; border-bottom: 1px solid var(--border-color-primary); }
#ops-repo-table .ops-table tr, #ops-repo-table .ops-table thead,
#ops-repo-table .ops-table tbody { border: none !important; }
#ops-repo-table .ops-table th { font-weight: 600; background: var(--table-even-background-fill); }
#ops-repo-table .ops-table tbody tr { cursor: pointer; background: var(--table-even-background-fill); }
#ops-repo-table .ops-table tbody tr:nth-child(odd) { background: var(--table-odd-background-fill); }
#ops-repo-table .ops-table tbody tr:hover { background: var(--background-fill-secondary); }
#ops-repo-table .ops-table tbody tr.sel { background: rgba(99,102,241,0.28); font-weight: 600; }

/* Phones and other narrow screens. The computer layout above is unchanged. */
@media (max-width: 640px) {
  /* Discover: five columns (safety, model, best file, size, fit), whole words */
  #ops-repo-table table.ops-table { table-layout: auto; font-size: var(--text-xs); }
  #ops-repo-table .ops-table col { width: auto !important; }
  #ops-repo-table .ops-table th:nth-child(3), #ops-repo-table .ops-table td:nth-child(3),
  #ops-repo-table .ops-table th:nth-child(4), #ops-repo-table .ops-table td:nth-child(4),
  #ops-repo-table .ops-table th:nth-child(5), #ops-repo-table .ops-table td:nth-child(5),
  #ops-repo-table .ops-table th:nth-child(9), #ops-repo-table .ops-table td:nth-child(9),
  #ops-repo-table .ops-table th:nth-child(10), #ops-repo-table .ops-table td:nth-child(10) {
    display: none; }
  #ops-repo-table .ops-table th, #ops-repo-table .ops-table td {
    overflow-wrap: break-word; padding: 6px 4px; }
  /* Chat: the conversation first, sized to the screen; the model controls below */
  .ops-chat-row { flex-direction: column-reverse !important; }
  #ops-chatbot { height: 48vh !important; max-height: 48vh !important; }
  /* Image: the picture sized to the screen */
  #ops-picture { height: auto !important; }
  #ops-picture img { max-height: 60vh; }
  /* Header: a small Quit button; no long engine path */
  #ops-quit-btn { min-width: max-content !important; width: auto !important;
    flex-grow: 0 !important; height: auto !important; white-space: nowrap;
    align-self: flex-start; padding: 6px 10px; }
  #ops-hw .ops-path { display: none; }
}
"""
REPO_HEADERS = ["🛡", "Model", "Type", "By", "Params", "Best file", "Size", "Fit",
                "⬇", "♥"]   # short: the legend above the table explains them
REPO_WIDTHS = [4, 25, 8, 10, 7, 13, 12, 9, 6, 6]     # % of the table width per column
REPO_ID_COL = 1
# Runs once when the page loads. A click on a row of the Discover table marks it at once
# and sends its repo id (plus a timestamp, so clicking the same row again still counts)
# to Python through a hidden textbox. Listening on the document keeps working after
# the table is redrawn.
PICK_ROW_JS = """
() => {
  document.addEventListener("click", (e) => {
    const tr = e.target.closest && e.target.closest("table.ops-table tbody tr[data-pick]");
    if (!tr) return;
    const box = document.querySelector("#ops-repo-pick textarea, #ops-repo-pick input");
    if (!box) return;
    tr.closest("table").querySelectorAll("tr.sel").forEach((r) => r.classList.remove("sel"));
    tr.classList.add("sel");
    box.value = tr.dataset.pick + "|" + Date.now();
    box.dispatchEvent(new Event("input", { bubbles: true }));
  });
}
"""
# Coming back to the page. Phones cut the connection of a page in the background, and
# Gradio 5's page never listens again after that (it says "Connection re-established",
# but every answer is lost), so the page has to be reloaded. This does it as soon as
# opStudio answers, and carries over what the browser would lose: unsent text, the tab,
# and whether a picture or video was awaited (the open chat comes back by its id). If the
# connection survived, a hidden button's handlers catch up instead, without a reload.
# Also replaces Gradio's warning that leaving the page on a phone loses your work.
WAKE_JS = """
() => {
  const LOST = "Connection to the server was lost", RISK = "On mobile, the connection can break";
  const FIELDS = ["ops-msg", "ops-img-prompt", "ops-vid-prompt"];
  let away = 0, broken = false, waking = false;
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const field = (id) => document.querySelector("#" + id + " textarea") ||
    document.querySelector("#" + id + " input");      // (the message box has file inputs too)
  const waits = (id) => (document.getElementById(id)?.textContent || "").includes("⏳");
  const tabs = () => [...document.querySelectorAll('button[role="tab"]')];
  const keep = () => {
    const back = { text: {}, picture: waits("ops-img-gen"), video: waits("ops-vid-gen"),
                   tab: tabs().find((t) => t.ariaSelected === "true")?.textContent.trim() };
    for (const id of FIELDS) if (field(id)?.value) back.text[id] = field(id).value;
    sessionStorage.setItem("opstudio-back", JSON.stringify(back));
  };
  const reload = () => { keep(); window.location.reload(); };
  const restore = async () => {
    const back = (OPS_BACK)();
    for (let i = 0; i < 40 && !(field("ops-msg") && tabs().length); i++) await wait(250);
    await wait(500);
    for (const [id, text] of Object.entries(back.text || {})) {
      const box = field(id);
      if (!box || box.value) continue;
      box.value = text;
      box.dispatchEvent(new Event("input", { bubbles: true }));
    }
    const tab = back.tab && tabs().find((t) => t.textContent.trim() === back.tab);
    if (tab && tab.ariaSelected !== "true") tab.click();
    sessionStorage.removeItem("opstudio-back");
  };
  const wake = async () => {
    if (waking || document.hidden || !(broken || (away && Date.now() - away > 1000))) return;
    waking = true;
    try {
      while (true) {
        if (document.hidden || document.getElementById("ops-quit")) return;
        try {
          const r = await fetch("gradio_api/app_id", { cache: "no-store" });
          if (r.status === 401) return reload();                       // sign in again
          if (r.ok) {
            const id = (await r.json()).app_id;
            if (broken || id !== window.gradio_config?.app_id) return reload();
            break;
          }
        } catch (e) { /* not back yet */ }
        await wait(1000);
      }
      away = 0;
      const box = field("ops-awake"), before = box && box.value;
      if (!box) return;
      document.getElementById("ops-wake").click();
      for (let i = 0; i < 25 && !broken && box.value === before; i++) await wait(200);
      if (box.value === before && !document.hidden) return reload();
      sessionStorage.removeItem("opstudio-back");
    } finally { waking = false; }
  };
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) return wake();
    away = away || Date.now();
    keep();                       // the phone may drop the page itself meanwhile
  });
  window.addEventListener("offline", () => { away = away || Date.now(); });
  window.addEventListener("online", () => setTimeout(wake, 1000));
  new MutationObserver((changes) => {
    for (const c of changes) for (const n of c.addedNodes) {
      const text = n.nodeType === 1 && n.textContent || "";
      if (text.includes(LOST)) { broken = true; setTimeout(wake, 500); }
      if (!text.includes(RISK)) continue;
      const parts = document.createTreeWalker(n, NodeFilter.SHOW_TEXT);
      while (parts.nextNode())
        if (parts.currentNode.data.includes(RISK))
          parts.currentNode.data = "This can take a while. You can leave this page: opStudio " +
            "keeps working, and shows the result when you come back.";
    }
  }).observe(document.body, { childList: true, subtree: true });
  restore();
}
"""
# What WAKE_JS kept before a reload. Read once, whichever script comes first.
BACK_JS = """() => window.opsBack = window.opsBack ||
  JSON.parse(sessionStorage.getItem("opstudio-back") || "{}")"""
WAKE_JS = WAKE_JS.replace("OPS_BACK", BACK_JS)


def waiting_js(what):
    """For the loads of follow_picture and follow_video: the Generate button's label (their
    first input) reads as waiting if this tab waited for `what` before the reload."""
    return f"(label, ...rest) => [({BACK_JS})().{what} ? '⏳' : label, ...rest]"


# The open chat's id, kept by the browser for this tab (it survives a reload).
KEEP_CHAT_JS = """(id) => { if (id) sessionStorage.setItem("opstudio-chat", id); }"""
FORGET_CHAT_JS = """(...args) => { sessionStorage.removeItem("opstudio-chat"); return args; }"""
KEPT_CHAT_JS = """() => [sessionStorage.getItem("opstudio-chat") || ""]"""
# Dark mode by default (add ?__theme=light to the address for light). The launcher
# already opens the page with ?__theme=dark; this covers bookmarks and plain URLs,
# and keeps it dark if the computer switches between light and dark meanwhile.
DARK_JS = """
() => {
  if (new URL(window.location.href).searchParams.get("__theme") === "light") return;
  document.body.classList.add("dark");
  window.matchMedia("(prefers-color-scheme: dark)")
    .addEventListener("change", () => document.body.classList.add("dark"));
}
"""
# Quit feedback in the browser: cover the page at once, then say when it has stopped
# (the server is gone afterwards, so the page can't update itself any more).
QUIT_START_JS = """
() => {
    let box = document.getElementById("ops-quit");
    if (!box) {
        box = document.createElement("div");
        box.id = "ops-quit";
        box.style.cssText = "position:fixed;inset:0;z-index:10000;display:flex;" +
            "align-items:center;justify-content:center;flex-direction:column;gap:12px;" +
            "background:rgba(15,23,42,0.88);color:#fff;font:600 22px system-ui,sans-serif;" +
            "text-align:center;padding:24px";
        document.body.appendChild(box);
    }
    box.innerHTML = "<div>⏻ Stopping opStudio…</div>" +
        "<div style='font-weight:400;font-size:16px;opacity:0.8'>Unloading the model.</div>";
}
"""
QUIT_DONE_JS = """
() => {
    const box = document.getElementById("ops-quit");
    if (box) box.innerHTML = "<div>✅ opStudio has stopped.</div>" +
        "<div style='font-weight:400;font-size:16px;opacity:0.8'>You can close this tab. " +
        "Start opStudio again from its shortcut.</div>";
}
"""
# Runs in the browser when "Set up image generation" is pressed.
SETUP_CONFIRM_JS = """
() => {
    const ok = window.confirm(
        "Set up image generation?\\n\\n" +
        "This downloads stable-diffusion.cpp, the engine that paints pictures, from its " +
        "official GitHub releases into opStudio's bin folder. With an NVIDIA GPU on " +
        "Windows that's about 1 GB (the CUDA build and its runtime); on a Mac about 50 MB.\\n\\n" +
        "Image models themselves are downloaded on the Discover tab.");
    return (ok ? "yes:" : "no:") + Date.now();
}
"""
# Runs in the browser when Load is pressed: says what loading will do and returns
# "yes:<time>" or "no:<time>" (the time makes every answer a change).
LOAD_CONFIRM_JS = """
(path, status, fit, ctx, ngl) => {
    if (!path) {
        window.alert("Pick a model first (download one on the Discover tab).");
        return "no:" + Date.now();
    }
    const name = String(path).split(/[\\\\/]/).pop();
    const loaded = (/✅ \\*\\*(.+?)\\*\\*/.exec(String(status || "")) || [])[1];
    const layers = Number(ngl) < 0 ? "all" : String(ngl);
    const lines = ["Context " + Number(ctx).toLocaleString() + " tokens · GPU layers: " + layers + "."];
    if (loaded === name) {
        lines.push("It's already loaded: this reloads it with these settings.");
    } else if (loaded) {
        lines.push("This replaces " + loaded + " (one model at a time). " +
                   "A reply that is still being written stops.");
    }
    fit = String(fit || "");
    if (fit.includes("🔴")) {
        lines.push("Warning: it probably doesn't fit in GPU memory, so loading may fail " +
                   "or it may run very slowly. Try a smaller context or fewer GPU layers.");
    } else if (fit.includes("🟡")) {
        lines.push("It may not fit entirely on the GPU, so it could run slowly.");
    }
    lines.push("Loading takes a minute or so.");
    const ok = window.confirm("Load " + name + "?\\n\\n" + lines.join("\\n\\n"));
    return (ok ? "yes:" : "no:") + Date.now();
}
"""
# Runs in the browser when Download is pressed: shows what's about to be downloaded and
# returns "yes:<time>" or "no:<time>" (the time makes every answer a change).
DOWNLOAD_CONFIRM_JS = """
(selected, card) => {
    const text = String(selected || "").trim();
    const file = (/`(.+?)`/.exec(text) || [])[1];
    if (!file) {
        window.alert("Click a model in the table first.");
        return "no:" + Date.now();
    }
    const parts = text.split(" · ");
    const quant = parts[1] || "";
    const size = parts[2] || "";
    const fit = parts[parts.length - 1] || "";
    const projector = parts.includes("includes the vision projector");
    const required = parts.find(p => p.startsWith("plus "));
    const html = String(card || "");
    const repo = (/font-weight:600">([^<]+)</.exec(html) || [, "Hugging Face"])[1]
        .replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
        .replace(/&quot;/g, '"').replace(/&#x27;/g, "'");
    const lines = [file + " (" + quant + ", " + size + ")" +
                   (projector ? ", including its vision projector (for images)." : ".")];
    if (required) {
        lines.push("It also downloads " + required.slice(5) + ": the model needs them " +
                   "to read the prompt and draw the result. They're shared with other " +
                   "models of the same family, so they download only once.");
    }
    if (fit.includes("🔴")) {
        lines.push("Warning: it's too big for this GPU, so it would run very slowly or not at all.");
    } else if (fit.includes("🟡")) {
        lines.push("It may not fit entirely on the GPU, so it could run slowly.");
    }
    if (html.includes("🛡 Caution")) {
        const why = [...html.matchAll(/class="ops-why"[^>]*>([\\s\\S]*?)<\\/li>/g)]
            .map(m => "• " + m[1].replace(/<[^>]+>/g, "").replace(/&quot;/g, '"')
                .replace(/&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
                .replace(/&amp;/g, "&"));
        lines.push("⛔ Rated CAUTION" + (why.length ? ":\\n" + why.join("\\n") :
                   ": its safety training was removed or weakened, or files were flagged. " +
                   "Read the reasons on the card before using it."));
    } else if (html.includes("🛡 Review")) {
        lines.push("⚠️ Not from a trusted source: check the reasons on the card.");
    }
    lines.push("It's saved on this computer. Large files can take a while to download.");
    const ok = window.confirm("Download from " + repo + "?\\n\\n" + lines.join("\\n\\n"));
    return (ok ? "yes:" : "no:") + Date.now();
}
"""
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


def stopped(latest):
    """The last item of a reply job that was stopped: (conversation, stats)."""
    conv, _ = latest
    if conv and conv[-1]["role"] == "assistant":
        conv = conv[:-1] + [dict(conv[-1], thinking_done=True)]
    return conv, "⏹ Stopped."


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



# Runs in the browser when 🗑 Delete is pressed under a picture or video: asks first and
# returns "yes:<time>" or "no:<time>". WHAT becomes "picture" or "video" (delete_js).
DELETE_CONFIRM_JS = """
(path) => {
    const what = "WHAT";
    const name = String(path || "").split(/[\\\\/]/).pop();
    if (!name) {
        window.alert("Nothing is selected.");
        return "no:" + Date.now();
    }
    const ok = window.confirm("Delete this " + what + "?\\n\\n" + name + "\\n\\n" +
        "It's deleted from opStudio's " + what + "s folder for good: this can't be undone.");
    return (ok ? "yes:" : "no:") + Date.now();
}
"""


def delete_js(what):
    """_ask_then dialog JS for deleting a `what` ("picture"/"video") whose path is the
    first input after the answer box."""
    return DELETE_CONFIRM_JS.replace("WHAT", what)


REWORK, EDIT = "Rework it", "Edit it as instructed"
BUSY = ("A picture or video is already being made: wait for it, or press Stop.")
PROMPT_HINT = "e.g. a watercolor fox in a snowy forest at dawn"
EDIT_HINT = "What to change, e.g. make the sky stormy · remove the cup · turn it into a sketch"
EDIT2_HINT = ("How to combine them, e.g. put the person from picture 1 into the scene in "
              "picture 2 · dress the man in picture 1 in the jacket from picture 2")


def _fit_size(width, height, area=1024 * 1024, multiple=64, lo=256, hi=2048):
    """A width and height with the picture's shape, about `area` pixels, in steps of
    `multiple` (what the sliders and every supported family accept)."""
    if not width or not height:
        return 1024, 1024
    scale = (area / (width * height)) ** 0.5
    fit = lambda v: int(max(lo, min(hi, round(v * scale / multiple) * multiple)))
    return fit(width), fit(height)


def _png_bytes(picture):
    """A PIL picture as PNG bytes (keeps transparency; the engine accepts RGBA)."""
    if picture is None:
        return None
    buf = io.BytesIO()
    picture.save(buf, format="PNG")
    return buf.getvalue()

def _ask_then(dialog_js, n_inputs, picks=()):
    """JS for btn.click(handler, [answer_box, *inputs], js=...): show a confirm dialog
    in the browser, then run the handler with its answer ("yes:..."/"no:...") in place
    of the answer box. The dialog gets the inputs at positions `picks` (counted from
    the first input after the answer box); every input is passed on unchanged.

    The dialog runs as part of the handler's own click, not as a separate browser-only
    step followed by .then(): Gradio 5 never runs a .then() after a browser-only step,
    so that would show the dialog and then do nothing."""
    args = ", ".join(f"rest[{i}]" for i in picks)
    return (f"async (_answer, ...rest) => [await ({dialog_js.strip()})({args}), "
            f"...rest.slice(0, {n_inputs})]")


def _relay(gen, wrap):
    """Yield wrap(message) for each progress message of `gen`; return gen's result."""
    while True:
        try:
            msg = next(gen)
        except StopIteration as stop:
            return stop.value
        yield wrap(msg)

def build_app(engine, images=None, startup=None, image_model=None):
    """startup: a startup.StartupLoad when opstudio.ini names a model to load at start
    (its progress and outcome show in the Chat tab's status line). image_model: the
    image model headless mode serves, chosen on the Image tab when the page opens."""
    gpu = hardware.detect_gpu()
    images = images or imagegen.ImageEngine()
    replies = jobs.Replies()
    for name in videogen.adopt():     # video files that landed among the chat models
        print(f"Moved video model file {name} to {paths.IMAGE_MODELS}")

    def chat_status():
        """The Chat tab's status: the engine's, plus what the startup load did."""
        return startup.status() if startup else engine.status()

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

    with gr.Blocks(title="opStudio", css=CSS,
                   js=f"() => {{ ({DARK_JS.strip()})(); ({PICK_ROW_JS.strip()})(); "
                      f"({WAKE_JS.strip()})(); }}") as demo:
        with gr.Row(equal_height=True, elem_id="ops-header"):
            gr.Markdown(f"# opStudio\nRun open models locally · version `{version.label()}`")
            quit_btn = gr.Button("⏻ Quit opStudio", variant="stop", size="sm", scale=0,
                                 elem_id="ops-quit-btn",
                                 min_width=160)
        quit_md = gr.Markdown()
        gr.Markdown(f"{hardware.gpu_summary(gpu)}  \n{engine.describe()}", elem_id="ops-hw")
        # in the page itself: Gradio forgets a gr.State an hour after the page is gone
        chat_id = gr.Textbox(visible="hidden", elem_id="ops-chat-id")
        wake_btn = gr.Button(visible="hidden", elem_id="ops-wake")     # see WAKE_JS
        awake = gr.Textbox(visible="hidden", elem_id="ops-awake")
        repo_state = gr.State({})     # {"files": {variant key: [files]}, "meta": {...}}

        with gr.Tab("Chat"):
            with gr.Row(elem_classes=["ops-chat-row"]):    # phones: chat first (CSS)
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
                    status_md = gr.Markdown(chat_status())
                    # refreshes the Chat tab while the startup load (opstudio.ini) runs
                    startup_timer = gr.Timer(2.0, active=bool(startup and startup.busy))
                    load_answer = gr.Textbox(visible=False)   # the confirm dialog's yes/no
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
                    chatbot = gr.Chatbot(label="Chat", height=620, elem_id="ops-chatbot",
                                         **CHATBOT_KW)
                    with gr.Row():
                        msg = gr.MultimodalTextbox(
                            placeholder="Type a message and press Enter · attach or paste images "
                                        "with a 🖼 vision model",
                            file_types=["image"], file_count="multiple",
                            show_label=False, scale=9, autofocus=True, elem_id="ops-msg")
                        stop_btn = gr.Button("Stop", scale=1)
                    stats_md = gr.Markdown()

        with gr.Tab("Image"):
            img_engine_md = gr.Markdown(images.describe())
            with gr.Row():
                setup_btn = gr.Button("⬇ Set up image generation", variant="primary",
                                      visible=not images.installed, scale=0, min_width=260)
            setup_answer = gr.Textbox(visible=False)       # the confirm dialog's yes/no
            setup_md = gr.Markdown()
            with gr.Row():
                with gr.Column(scale=1, min_width=320):
                    img_model_dd = gr.Dropdown(
                        label="Image model", choices=imagegen.installed_models(), value=None,
                        info="Download one on the Discover tab (🎨 rows). Supported: "
                             + imagekits.supported_names())
                    img_info_md = gr.Markdown()
                    parts_btn = gr.Button("⬇ Download missing parts", visible=False)
                    img_src = gr.Image(
                        label="Start from a picture (optional): upload, paste, or use ✏️ "
                              "below a picture you made",
                        type="pil", sources=["upload", "clipboard"], height=220)
                    img_mode = gr.Radio(
                        [EDIT, REWORK], value=EDIT, visible=False,
                        label="What to do with the picture",
                        info="Edit: change just what you ask, keep the rest. Rework: "
                             "repaint it in the prompt's direction.")
                    # What the user chose, kept while a model that can only rework is picked
                    img_want = gr.State(EDIT)
                    img_src2 = gr.Image(
                        label="Picture 2 (optional): to combine with the first one. In "
                              "the instruction, call them picture 1 and picture 2",
                        type="pil", sources=["upload", "clipboard"], height=180,
                        visible=False)
                    img_strength = gr.Slider(
                        minimum=0.05, maximum=1.0, value=0.6, step=0.05, visible=False,
                        label="Strength",
                        info="How much to change: low stays close to the picture, high "
                             "repaints most of it")
                    img_prompt = gr.Textbox(label="Prompt", lines=4, elem_id="ops-img-prompt",
                                            placeholder="e.g. a watercolor fox in a snowy "
                                                        "forest at dawn")
                    with gr.Accordion("More settings", open=False):
                        img_negative = gr.Textbox(label="Negative prompt (what to avoid)",
                                                  lines=2)
                        with gr.Row():
                            img_w = gr.Slider(minimum=256, maximum=2048, value=1024, step=64,
                                              label="Width")
                            img_h = gr.Slider(minimum=256, maximum=2048, value=1024, step=64,
                                              label="Height")
                        img_steps = gr.Slider(minimum=1, maximum=60, value=20, step=1,
                                              label="Steps",
                                              info="More steps: more detail, slower")
                        img_cfg = gr.Slider(minimum=0, maximum=15, value=1.0, step=0.5,
                                            label="CFG scale",
                                            info="How strictly to follow the prompt; most "
                                                 "new models want 1")
                        img_seed = gr.Number(value=-1, precision=0,
                                             label="Seed (-1 = random; reuse one to repeat "
                                                   "a picture)")
                    with gr.Row():
                        gen_btn = gr.Button("🎨 Generate", variant="primary",
                                            elem_id="ops-img-gen")
                        img_stop_btn = gr.Button("Stop")
                    img_status_md = gr.Markdown()
                with gr.Column(scale=2):
                    img_out = gr.Image(label="Picture", type="pil", interactive=False,
                                       height=620, elem_id="ops-picture")
                    with gr.Row():
                        use_btn = gr.Button("✏️ Edit or rework this picture", size="sm",
                                            visible=False)
                        img_del_btn = gr.Button("🗑 Delete this picture", size="sm",
                                                variant="stop", visible=False)
                    img_gallery = gr.Gallery(label="Your pictures, newest first: click one "
                                                   "to show it above",
                                             columns=6, height=180, allow_preview=False)
                    gr.Markdown(f"Pictures are saved in `{paths.IMAGES}`")
            img_session = gr.State([])     # paths of saved pictures, newest first
            img_current = gr.Textbox(visible=False)   # path of the picture shown above
            img_del_answer = gr.Textbox(visible=False)

        video_load, video_follow = videotab.build(images, engine)

        with gr.Tab("Discover"):
            gr.Markdown(
                "Search Hugging Face for **GGUF** models. Repos from `unsloth`, `bartowski`, "
                "`lmstudio-community` and the model makers themselves are reliable sources. "
                "Each repo holds the same model in several sizes (quantizations): opStudio "
                "picks the **best file for you**, the highest quality that fits fully on your "
                "GPU at the context length set on the Chat tab (Q8 > Q6 > Q5 > Q4 > Q3).\n\n"
                "**Vision models** (e.g. Gemma 3, Qwen-VL, Mistral Small) come with an "
                "`mmproj` vision projector; it's downloaded with the model so you can chat "
                "about images.\n\n"
                + SAFETY_LEGEND)
            with gr.Row():
                search_tb = gr.Textbox(label="Search", scale=5,
                                       placeholder="e.g. qwen3 8b, gemma-3 12b, qwen2.5-vl 7b")
                search_btn = gr.Button("Search", variant="primary", scale=1)
            trusted_cb = gr.Checkbox(value=True, label="Show only ✅ trusted sources "
                                     "(the model's maker, or a well-known converter of the original)")
            search_md = gr.Markdown()
            # No frame, no padding, no height limit: the page itself scrolls, not the table.
            repo_table = gr.HTML(visible=False, elem_id="ops-repo-table", container=False,
                                 padding=False)
            # Row clicks arrive here from PICK_ROW_JS: "<repo id>|<timestamp>". In the page
            # but not shown ("hidden"), so the script can find it.
            repo_pick = gr.Textbox(visible="hidden", elem_id="ops-repo-pick")
            repo_card = gr.HTML()
            projector_cb = gr.Checkbox(value=True, visible=False)
            selected_md = gr.Markdown()
            download_btn = gr.Button("Download", variant="primary", interactive=False)
            download_answer = gr.Textbox(visible=False)   # the confirm dialog's yes/no
            download_md = gr.Markdown(f"Models are stored in `{paths.MODELS}`")
            search_state = gr.State([])    # search hits shown, in table order
            all_hits = gr.State([])        # every hit, before the trusted-only filter

        # ----- chat tab handlers -----

        def refresh_models(current):
            choices = catalog.local_models()
            n = len(choices)
            gr.Info(f"{n} downloaded model{'s' if n != 1 else ''} found." if n else
                    "No downloaded models yet: get one on the Discover tab.")
            values = {v for _, v in choices}
            return gr.update(choices=choices, value=current if current in values else None)

        def show_model_card(model_path):
            if not model_path:
                return ""
            return modelinfo.card_html(catalog.local_meta(model_path),
                                       title=Path(model_path).name)

        def do_load(answer, model_path, n_ctx, n_gpu, _status=None, _fit=None):
            """Runs after the browser's confirm dialog; does nothing unless it said yes."""
            ready = gr.update(value="Load", interactive=True)
            if not str(answer or "").startswith("yes"):
                yield gr.update(), gr.update()            # cancelled: nothing changes
                return
            if not model_path:
                raise gr.Error("Pick a model first (download one on the Discover tab).")
            if images.swap and images.swap.users:
                gr.Warning("A picture or video is being made and needs the GPU: load the "
                           "model when it's done.")
                yield gr.update(), ready
                return
            name = Path(model_path).name
            yield (f"⏳ Loading **{name}**… a large model can take a minute.",
                   gr.update(value="⏳ Loading…", interactive=False))
            try:
                if images.swap:
                    images.stop()       # idle, but maybe still holding GPU memory
                engine.load(model_path, int(n_ctx), int(n_gpu),
                            catalog.find_projector(model_path))
            except Exception as e:   # show the reason (e.g. out of VRAM) in the UI
                gr.Warning(f"Couldn't load {name}: see the details under the Load button.")
                yield f"❌ Load failed:\n\n```\n{e}\n```", ready
                return
            gr.Info(f"✅ {name} is loaded: start chatting.")
            yield engine.status(), ready

        def do_unload():
            name = engine.model_name or engine.aside_name
            engine.unload()             # one set aside won't come back, either
            gr.Info(f"{name} unloaded: its GPU memory is free again." if name else
                    "No model was loaded.")
            return engine.status()

        def write_reply(conv, sys_prompt, temp, tp, max_tok):
            """A reply job's steps: (conversation so far, stats) as it's written."""
            yield conv, WAITING
            current = conv
            try:
                messages = build_messages(sys_prompt, conv, engine.vision)
                for ev in engine.chat(messages, temp, tp, max_tok):
                    current = conv + [assistant_turn(ev)]
                    yield current, ev["stats"]
            except Exception as e:
                yield current, f"❌ {e}"

        def respond(mm, cid, sys_prompt, temp, tp, max_tok):
            """Outputs: chatbot, msg, chat_id, stats."""
            mm = mm or {}
            text = (mm.get("text") or "").strip()
            files = list(mm.get("files") or [])
            unchanged = (gr.update(),) * 4
            if not text and not files:
                yield unchanged
                return
            if not engine.loaded:
                gr.Warning(f"{engine.aside_name} is unloaded while a picture or video is "
                           "made. It loads again by itself: try again in a moment."
                           if engine.aside and not engine.aside_problem else "Load a model first.")
                yield unchanged
                return
            if files and not engine.vision:
                gr.Warning("This model can't see images — load a 🖼 model downloaded with its "
                           "vision projector. Sending the text only.")
                files = []
                if not text:
                    yield unchanged
                    return
            if replies.running(cid):
                gr.Warning("The last reply is still being written: wait for it, or press Stop.")
                yield unchanged
                return
            conv = chats.load(cid)["messages"] if chats.exists(cid) else []
            cid = cid if conv else chats.new_id()
            conv.append({"role": "user", "content": text,
                         "images": chats.store_images(cid, files)})
            model = engine.model_name
            chats.save(cid, conv, sys_prompt, model)
            job = replies.start(cid, write_reply(conv, sys_prompt, float(temp), float(tp),
                                                 int(max_tok)),
                                on_end=lambda last: chats.save(cid, last[0], sys_prompt, model))
            # an update, not the bare value: Gradio's page edits a bare value in place when
            # the next item comes, which breaks the box if it isn't drawn yet
            yield to_display(conv), gr.update(value=dict(EMPTY_INPUT)), cid, WAITING
            if job is not None:           # None: another page just sent one to this chat
                for conv, stats in job.follow():
                    yield to_display(conv), gr.update(), gr.update(), stats

        def stop_reply(cid):
            """Ends the reply, keeping what's written; its follower shows the rest."""
            job = replies.last(cid)
            if job is None or not job.finish(stopped):
                gr.Info("No reply is being written.")

        def new_chat():
            gr.Info("Started a new chat.")
            return [], "", ""

        def show_chat(cid):
            """A saved chat, then its reply as it's written, if one is. Outputs: chatbot,
            chat_id, system, stats."""
            d = chats.load(cid)
            yield to_display(d["messages"]), cid, d.get("system", DEFAULT_SYSTEM), ""
            job = replies.last(cid)
            if job is not None:
                for conv, stats in job.follow():
                    yield to_display(conv), gr.update(), gr.update(), stats

        def open_chat(cid):
            if cid:
                yield from show_chat(cid)
            else:
                yield (gr.update(),) * 4

        def reopen_chat(cid):
            """The page was (re)loaded: open the chat this browser tab had open.
            Outputs: show_chat's, then the list of saved chats."""
            listed = gr.update(choices=chats.choices())
            if not chats.exists(cid):
                yield gr.update(), "", gr.update(), gr.update(), listed
                return
            for out in show_chat(cid):
                yield out + (listed,)

        def wake_chat(cid, stats):
            """The page is back after losing its connection, maybe mid-reply. Outputs:
            chatbot, stats."""
            job = replies.last(cid)
            if job is None or (job.done and stats not in UNFINISHED):
                yield gr.update(), gr.update()
                return
            for conv, stats in job.follow():
                yield to_display(conv), stats

        def wake_model(label):
            """Outputs: status, Load button."""
            while engine.loading and str(label).startswith("⏳"):
                yield gr.update(), gr.update()
                time.sleep(0.5)
            yield chat_status(), gr.update(value="Load", interactive=True)

        def delete_chat(cid):
            if cid:
                replies.forget(cid)
                chats.delete(cid)
                gr.Info("Chat deleted.")
            else:
                gr.Info("This chat isn't saved yet, so there's nothing to delete. "
                        "It was cleared.")
            return [], "", gr.update(choices=chats.choices(), value=None), ""

        def do_quit():
            """Stop the model and the app (there may be no console to close)."""
            tray.hide()                 # headless in the background has an icon
            replies.finish_all(stopped)     # keep what's written so far
            if images.swap:
                images.swap.close()
            engine.unload()
            images.stop()
            threading.Timer(1.0, lambda: os._exit(0)).start()   # let this reply reach the page
            return "**opStudio has stopped.** You can close this browser tab."

        # The overlay script runs as part of the Quit click itself (see _ask_then).
        quit_btn.click(do_quit, None, quit_md,
                       js=f"() => {{ ({QUIT_START_JS.strip()})(); return []; }}").then(
            None, js=QUIT_DONE_JS)
        refresh_btn.click(refresh_models, model_dd, model_dd)
        gr.on([model_dd.change, ctx.change], fit_text, [model_dd, ctx], fit_md)
        model_dd.change(show_model_card, model_dd, model_card)
        # inputs after the answer box: path, ctx, ngl, status, fit; the dialog wants
        # (path, status, fit, ctx, ngl)
        load_btn.click(do_load, [load_answer, model_dd, ctx, ngl, status_md, fit_md],
                       [status_md, load_btn], js=_ask_then(LOAD_CONFIRM_JS, 5, (0, 3, 4, 1, 2)))
        unload_btn.click(do_unload, None, status_md)

        reply = msg.submit(respond,
                           [msg, chat_id, system, temperature, top_p, max_tokens],
                           [chatbot, msg, chat_id, stats_md])
        list_chats = lambda: gr.update(choices=chats.choices())
        reply.then(list_chats, None, saved_dd)
        stop_btn.click(stop_reply, chat_id, None)

        # Whatever shows a chat ends what followed another one (`cancels`): only the
        # following stops, the reply itself goes on and is saved in its chat.
        shown = [chatbot, chat_id, system, stats_md]
        reopen = demo.load(reopen_chat, chat_id, shown + [saved_dd], js=KEPT_CHAT_JS,
                           concurrency_limit=None)
        woken = wake_btn.click(wake_chat, [chat_id, stats_md], [chatbot, stats_md],
                               cancels=[reply, reopen], concurrency_limit=None)
        woken.then(list_chats, None, saved_dd)
        opened = saved_dd.input(open_chat, saved_dd, shown, cancels=[reply, reopen, woken],
                                concurrency_limit=None)
        wake_btn.click(None, None, None, cancels=[opened])
        followers = [reply, reopen, woken, opened]
        new_btn.click(new_chat, None, [chatbot, chat_id, stats_md], cancels=followers,
                      js=FORGET_CHAT_JS)
        delete_btn.click(delete_chat, chat_id, [chatbot, chat_id, saved_dd, stats_md],
                         cancels=followers, js=FORGET_CHAT_JS)
        chat_id.change(None, chat_id, None, js=KEEP_CHAT_JS)
        wake_btn.click(lambda: str(time.time()), None, awake, concurrency_limit=None)
        wake_btn.click(wake_model, load_btn, [status_md, load_btn], concurrency_limit=None)

        # ----- discover tab handlers -----

        def _html_table(rows, selected_row):
            """The results as an HTML table; each row carries its repo id for clicks."""
            cols = "".join(f'<col style="width:{w}%">' for w in REPO_WIDTHS)
            head = "".join(f"<th>{html.escape(h)}</th>" for h in REPO_HEADERS)
            body = []
            for i, r in enumerate(rows):
                cls = ' class="sel"' if i == selected_row else ""
                cells = "".join(f"<td>{html.escape(str(c))}</td>" for c in r)
                pick = html.escape(r[REPO_ID_COL], quote=True)
                body.append(f'<tr data-pick="{pick}"{cls}>{cells}</tr>')
            return ('<table class="ops-table"><caption>Most downloaded first: click a row '
                    f'to download it</caption><colgroup>{cols}</colgroup><thead><tr>{head}'
                    f'</tr></thead><tbody>{"".join(body)}</tbody></table>')

        def _details(hits):
            """{repo id: (variants, projectors, meta) or exception} for the shown hits."""
            return catalog.details_many([h["id"] for h in hits])

        def _is_image(meta):
            return (meta or {}).get("type") in ("image-gen", "image-edit")

        def _kit(meta):
            """The image kit for an image model opStudio can run, else None."""
            if (meta or {}).get("type") not in ("image-gen", "image-edit"):
                return None
            return imagekits.kit_for(meta.get("repo"), meta.get("base"))

        def _is_video(meta):
            return (meta or {}).get("type") == "video-gen"

        def _vkit(meta):
            """The video kit for a video model the Video tab can run, else None."""
            if not _is_video(meta):
                return None
            return videokits.for_repo(meta.get("repo")) or videokits.for_repo(meta.get("base"))

        def _ctx_for(meta, n_ctx):
            """Image and video models have no chat context: their fit is the weights."""
            return 0 if _is_image(meta) or _is_video(meta) else int(n_ctx)

        def _pick(details, n_ctx):
            """(best variant or None, projector (name, size) or None) for one repo."""
            vs, projectors, meta = details
            if _is_image(meta):
                if _kit(meta) is None:
                    return None, None            # an image model opStudio can't run
                return catalog.best_variant(vs, 0, 0, gpu), None
            if _is_video(meta):
                if _vkit(meta) is None:
                    return None, None            # a video model opStudio can't run
                return catalog.best_variant(vs, 0, 0, gpu), None
            proj = projectors[0] if projectors else None
            return (catalog.best_variant(vs, proj[1] if proj else 0, int(n_ctx), gpu), proj)

        def _size_text(v, proj):
            total = (v.size + (proj[1] if proj else 0)) / hardware.GIB
            parts = len(v.files)
            return f"{total:.1f} GB" + (f" in {parts} parts" if parts > 1 else "")

        def _star_index(hits, details, n_ctx):
            """Row of the best pick overall: the biggest model whose best file fits fully
            on the GPU (more parameters first, then the bigger, higher-quality file).
            ⛔ Caution models are never starred. None if nothing fits."""
            best_i, best_rank = None, None
            for i, h in enumerate(hits):
                d = details.get(h["id"])
                if (not isinstance(d, tuple) or d[2]["level"] == "caution" or _is_image(d[2])
                        or _is_video(d[2])):
                    continue
                v, proj = _pick(d, n_ctx)
                if v is None:
                    continue
                total = v.size + (proj[1] if proj else 0)
                if hardware.fit_badge(hardware.estimate_need_gb(total, int(n_ctx)), gpu)[0] != "🟢":
                    continue
                rank = (h.get("params") or 0, v.size)
                if best_rank is None or rank > best_rank:
                    best_i, best_rank = i, rank
            return best_i

        def _repo_table(hits, n_ctx, selected=None):
            rows, sel = [], None
            details = _details(hits)
            star = _star_index(hits, details, n_ctx)
            for i, h in enumerate(hits):
                d = details.get(h["id"])
                m = d[2] if isinstance(d, tuple) else h["meta"]
                _, emoji, _ = modelinfo.LEVELS[m["level"]]
                maker = m["maker"].split(" (")[0] + ("?" if m.get("maker_guessed") else "")
                if not isinstance(d, tuple):
                    best, size, fit = "❔ unreadable", "", ""
                else:
                    v, proj = _pick(d, n_ctx)
                    kit, vkit = _kit(m), _vkit(m)
                    if v is None:
                        best = "can't run yet" if _is_image(m) or _is_video(m) else "none"
                        size, fit = "", ""
                    else:
                        need = hardware.estimate_need_gb(v.size + (proj[1] if proj else 0),
                                                         _ctx_for(m, n_ctx))
                        best = (("★ " if i == star else "") + v.quant
                                + (" + 🖼" if proj else "") + (" 🎨" if kit else "")
                                + (" 🎬" if vkit else ""))
                        size, fit = _size_text(v, proj), hardware.fit_short(need, gpu)
                        extra = (imagegen.missing_gb(kit) if kit else
                                 sum(p.gb for p in videogen.missing_parts(vkit)) if vkit else 0)
                        if extra:
                            size += f" + {extra:.1f} GB parts"
                rows.append([emoji, h["id"], modelinfo.type_label(m["type"]).split(" (")[0],
                             maker, catalog.fmt_params(h.get("params")), best, size, fit,
                             catalog.fmt_count(h["downloads"]), str(h["likes"])])
                if h["id"] == selected:
                    sel = i
            return _html_table(rows, sel)

        def _selection(rstate, n_ctx, with_projector=True):
            """Outputs for the chosen repo's best file: selected text, download button."""
            key = (rstate or {}).get("best")
            if not key:
                return "", gr.update(value="Download", interactive=False)
            proj = rstate.get("projector") if with_projector else None
            kit = imagekits.by_recipe(rstate.get("kit")) if rstate.get("kit") else None
            vkit = videokits.by_key(rstate.get("video")) if rstate.get("video") else None
            files = rstate["files"][key]
            total = rstate["sizes"][key] + (proj[1] if proj else 0)
            ctx_used = 0 if kit or vkit else int(n_ctx)
            emoji, label = hardware.fit_badge(hardware.estimate_need_gb(total, ctx_used), gpu)
            size_txt = f"{total / hardware.GIB:.1f} GB" + (
                f" in {len(files)} parts" if len(files) > 1 else "")
            quant = rstate["quants"][key]
            extra, button_size = (" · includes the vision projector" if proj else ""), size_txt
            if kit or vkit:
                missing = imagegen.missing_parts(kit) if kit else videogen.missing_parts(vkit)
                if missing:
                    gb = sum(p.gb for p in missing)
                    extra = (f" · plus {gb:.1f} GB of required parts "
                             f"({', '.join(p.label for p in missing)})")
                    button_size = f"{size_txt} + {gb:.1f} GB parts"
                else:
                    extra = " · its other parts are already downloaded"
            return (f"**Selected:** `{key}` (the best file for your GPU) · {quant} · "
                    f"{size_txt}{extra} · {emoji} {label}",
                    gr.update(value=f"⬇ Download {quant} ({button_size})", interactive=True))

        def _filtered(hits, only_trusted, n_ctx, selected=None):
            """Outputs: message, repo table, shown hits."""
            shown = [h for h in hits if h["meta"]["level"] == "trusted"] if only_trusted else hits
            hidden = len(hits) - len(shown)
            note = f"{len(shown)} models shown"
            if hidden:
                note += f" ({hidden} hidden: not from a trusted source)"
            if not shown:
                return (note + ". Untick “Show only trusted sources” to see them.",
                        gr.update(visible=False), [])
            note += (". **Best file for you** is the highest-quality file that fits fully on "
                     "your GPU; 🟡/🔴 means even the usual Q4_K_M doesn't. ★ marks the best "
                     "pick overall: the biggest model here that fits fully. 🖼 = includes the vision "
                     "projector, 🎨 = an image model for the Image tab (its text encoder and VAE "
                     "download with it), 🎬 = a video model for the Video tab (likewise), "
                     "⬇ = downloads, ♥ = likes.")
            return note, gr.update(value=_repo_table(shown, n_ctx, selected), visible=True), shown

        def on_trusted_toggle(hits, only_trusted, n_ctx, rstate):
            if not hits:
                return gr.update(), gr.update(), gr.update()
            return _filtered(hits, only_trusted, n_ctx, (rstate or {}).get("repo"))

        def _cleared():
            """The selection area, emptied: card, projector box, repo state, selected text,
            download button."""
            return ("", gr.update(visible=False, value=False), {}, "",
                    gr.update(value="Download", interactive=False))

        def do_search(query, n_ctx, only_trusted):
            """Outputs: message, repo table, shown hits, all hits, the selection area, then
            the Search button (busy while searching)."""
            ready = gr.update(value="Search", interactive=True)
            busy = gr.update(value="⏳ Searching…", interactive=False)
            keep = (gr.update(),) * 8
            q = (query or "").strip()
            yield (f"🔎 Searching Hugging Face for **{q}**…" if q else
                   "🔎 Loading the most downloaded models…",) + keep + (busy,)
            try:
                hits = catalog.search(query, limit=50)
            except Exception as e:
                yield (f"❌ Search failed: {e}", gr.update(visible=False), [], []) + \
                    _cleared() + (ready,)
                return
            if not hits:
                yield ("No GGUF repos found — try fewer or different words.",
                       gr.update(visible=False), [], []) + _cleared() + (ready,)
                return
            n = sum(h["meta"]["level"] == "trusted" for h in hits) if only_trusted else len(hits)
            yield (f"🔎 Found {n} models; checking which file suits your GPU…",) + keep + (busy,)
            yield _filtered(hits, only_trusted, n_ctx) + (hits,) + _cleared() + (ready,)

        def on_repo_pick(pick, hits, n_ctx):
            """A row was clicked ("<repo id>|<timestamp>"). Outputs: repo table, then the
            selection area."""
            repo = (pick or "").rsplit("|", 1)[0]
            if repo not in {h["id"] for h in hits}:
                return (gr.update(),) + _cleared()
            table = _repo_table(hits, n_ctx, selected=repo)
            try:
                vs, projectors, meta = catalog.repo_details_cached(repo)
            except Exception as e:
                return (table, f"❌ Couldn't list files of `{repo}`: {e}") + _cleared()[1:]
            card = modelinfo.card_html(meta)
            if not vs:
                return (table, card + "<p>No GGUF files in this repo.</p>") + _cleared()[1:]
            if _is_image(meta) and _kit(meta) is None:
                return (table, card + "<p>opStudio can't run this image model yet. On the "
                        f"Image tab it can run: {imagekits.supported_names()}.</p>") \
                    + _cleared()[1:]
            if _is_video(meta) and _vkit(meta) is None:
                return (table, card + "<p>opStudio can't run this video model yet. On the "
                        f"Video tab it can run: {videokits.names()}.</p>") + _cleared()[1:]
            best, proj = _pick((vs, projectors, meta), n_ctx)
            kit, vkit = _kit(meta), _vkit(meta)
            rstate = {"repo": repo, "meta": meta, "order": [v.key for v in vs],
                      "files": {v.key: v.files for v in vs},
                      "sizes": {v.key: v.size for v in vs},
                      "quants": {v.key: v.quant for v in vs},
                      "projector": list(proj) if proj else None, "best": best.key,
                      "kit": kit.recipe if kit else None,
                      "video": vkit.key if vkit else None}
            if proj:
                proj_upd = gr.update(visible=True, value=True,
                                     label=f"🖼 Also download the vision projector ({proj[0]}, "
                                           f"{proj[1] / hardware.GIB:.2f} GB): needed to chat "
                                           "about images")
            else:
                proj_upd = gr.update(visible=False, value=False)
            sel_text, btn = _selection(rstate, n_ctx)
            return table, card, proj_upd, rstate, sel_text, btn

        def on_projector_toggle(rstate, n_ctx, with_projector):
            """Outputs: selected text, download button."""
            return _selection(rstate, n_ctx, with_projector)

        def on_ctx_change(hits, rstate, n_ctx, with_projector):
            """Re-rate the fit and re-pick the best files when the context length changes."""
            repo_upd = (gr.update(value=_repo_table(hits, n_ctx, (rstate or {}).get("repo")))
                        if hits else gr.update())
            if not rstate:
                return repo_upd, gr.update(), gr.update(), gr.update()
            vs = [catalog.Variant(key=k, quant=rstate["quants"][k], files=rstate["files"][k],
                                  size=rstate["sizes"][k]) for k in rstate["order"]]
            proj = rstate.get("projector")
            if rstate.get("kit"):            # image models: context length doesn't apply
                best = catalog.best_variant(vs, 0, 0, gpu)
            else:
                best = catalog.best_variant(vs, proj[1] if proj else 0, int(n_ctx), gpu)
            rstate = dict(rstate, best=best.key)
            sel_text, btn = _selection(rstate, n_ctx, with_projector)
            return repo_upd, rstate, sel_text, btn

        def do_download(answer, rstate, with_projector, n_ctx, _selected=None, _card=None):
            """Runs after the browser's confirm dialog; does nothing unless it said yes.

            Outputs: download message, Chat tab model list, Download button (busy while
            downloading), Image tab model list."""
            if not str(answer or "").startswith("yes"):
                yield (gr.update(),) * 4                    # cancelled: nothing downloaded
                return
            key = (rstate or {}).get("best")
            if not key or key not in rstate.get("files", {}):
                raise gr.Error("Click a model in the table first.")
            repo = rstate["repo"]
            kit = imagekits.by_recipe(rstate.get("kit")) if rstate.get("kit") else None
            vkit = videokits.by_key(rstate.get("video")) if rstate.get("video") else None
            projector = rstate["projector"][0] if with_projector and rstate.get("projector") else None
            ready = _selection(rstate, n_ctx, with_projector)[1]
            parts = (imagegen.missing_parts(kit) if kit else
                     videogen.missing_parts(vkit) if vkit else [])
            also = (" and the parts it needs (" + ", ".join(p.label for p in parts) + ")"
                    if parts else "")
            files = rstate["files"][key]
            total = rstate["sizes"][key] + (rstate["projector"][1] if projector else 0) \
                + sum(int(p.gb * 1e9) for p in parts)
            prog = progress_mod.Progress(total, len(files) + bool(projector) + len(parts))
            yield (f"⬇ Downloading `{key}`{also} from Hugging Face… You can keep using the "
                   "other tabs meanwhile.",
                   gr.update(), gr.update(value="⏳ Downloading…", interactive=False),
                   gr.update())
            if vkit:
                work = lambda: videogen.download(vkit, prog, repo, files)
            elif kit:
                work = lambda: imagegen.download_model(repo, files, kit, rstate.get("meta"),
                                                       progress=prog)
            else:
                work = lambda: catalog.download(repo, files, projector, rstate.get("meta"),
                                                progress=prog)
            try:
                path = yield from _relay(
                    progress_mod.watch(work, prog),
                    lambda msg: (msg + "\n\nYou can keep using the other tabs meanwhile.",
                                 gr.update(),
                                 gr.update(value=f"⏳ Downloading… {prog.percent()}%",
                                           interactive=False),
                                 gr.update()))
            except Exception as e:
                hint = ""
                if "gated" in str(e).lower() or "401" in str(e) or "403" in str(e):
                    hint = ("\n\nThis model is gated: accept its license on huggingface.co, "
                            "then set an `HF_TOKEN` environment variable and restart opStudio.")
                gr.Warning(f"Download of {key} failed: see the details under the button.")
                yield f"❌ Download failed: {e}{hint}", gr.update(), ready, gr.update()
                return
            if vkit:
                gr.Info(f"✅ {key} downloaded: it's ready on the Video tab.")
                yield (f"✅ Downloaded to `{path}`. Open the **Video** tab and pick "
                       f"**{vkit.name}**.",
                       gr.update(), _selection(rstate, n_ctx, with_projector)[1], gr.update())
                return
            if kit:
                gr.Info(f"✅ {key} downloaded: it's ready on the Image tab.")
                yield (f"✅ Downloaded to `{path}` — it's selected on the **Image** tab; "
                       "type a prompt there and press Generate.",
                       gr.update(), _selection(rstate, n_ctx, with_projector)[1],
                       gr.update(choices=imagegen.installed_models(), value=path))
                return
            extra = " with its vision projector (🖼 images enabled)" if projector else ""
            gr.Info(f"✅ {key} downloaded: it's selected on the Chat tab, press Load.")
            yield (f"✅ Downloaded to `{path}`{extra} — it's selected on the Chat tab; "
                   "press Load.",
                   gr.update(choices=catalog.local_models(), value=path), ready, gr.update())

        selection_area = [repo_card, projector_cb, repo_state, selected_md, download_btn]
        gr.on([search_btn.click, search_tb.submit], do_search, [search_tb, ctx, trusted_cb],
              [search_md, repo_table, search_state, all_hits] + selection_area + [search_btn])
        trusted_cb.change(on_trusted_toggle, [all_hits, trusted_cb, ctx, repo_state],
                          [search_md, repo_table, search_state])
        repo_pick.input(on_repo_pick, [repo_pick, search_state, ctx],
                        [repo_table] + selection_area)
        projector_cb.input(on_projector_toggle, [repo_state, ctx, projector_cb],
                           [selected_md, download_btn])
        ctx.change(on_ctx_change, [search_state, repo_state, ctx, projector_cb],
                   [repo_table, repo_state, selected_md, download_btn])
        # inputs after the answer box: rstate, projector, ctx, selected text, card; the
        # dialog wants (selected text, card)
        download_btn.click(do_download,
                           [download_answer, repo_state, projector_cb, ctx, selected_md,
                            repo_card],
                           [download_md, model_dd, download_btn, img_model_dd],
                           js=_ask_then(DOWNLOAD_CONFIRM_JS, 5, (3, 4)))

        # ----- image tab handlers -----

        def _engine_ui():
            return images.describe(), gr.update(visible=not images.installed)

        def do_setup(answer):
            """Outputs: setup message, engine line, setup button."""
            if not str(answer or "").startswith("yes"):
                yield gr.update(), gr.update(), gr.update()
                return
            if images.installing:
                gr.Info("The image engine is already being set up.")
                yield gr.update(), gr.update(), gr.update()
                return
            images.installing = True
            yield ("⬇ Downloading stable-diffusion.cpp from GitHub… this can take a few "
                   "minutes.", gr.update(), gr.update(value="⏳ Setting up…", interactive=False))
            prog = progress_mod.Progress()
            try:
                yield from _relay(
                    progress_mod.watch(lambda: fetch_sd.install(prog.set), prog,
                                       "Downloading stable-diffusion.cpp"),
                    lambda msg: (msg, gr.update(),
                                 gr.update(value=f"⏳ Setting up… {prog.percent()}%",
                                           interactive=False)))
            except Exception as e:
                gr.Warning("Setting up image generation failed: see the details.")
                yield (f"❌ Setup failed:\n\n```\n{e}\n```", images.describe(),
                       gr.update(value="⬇ Set up image generation", interactive=True))
                return
            finally:
                images.installing = False
            gr.Info("✅ Image generation is set up.")
            yield ("✅ Image generation is set up. Download an image model on the Discover "
                   "tab (🎨 rows), then come back here.", images.describe(),
                   gr.update(visible=False))

        def on_img_model(path):
            """Outputs: info text, missing-parts button, width, height, steps, CFG."""
            kit = imagegen.kit_of(path) if path else None
            if kit is None:
                return ("", gr.update(visible=False), gr.update(), gr.update(), gr.update(),
                        gr.update())
            missing = imagegen.missing_parts(kit)
            lines = [f"**{kit.name}** · sd.cpp recipe `{kit.recipe}`"]
            if kit.note:
                lines.append(kit.note)
            lines.append("✏️ Can also edit a picture by instruction." if kit.edit else
                         "Can rework a picture you give it, but not edit by instruction "
                         f"(models that can: {imagekits.editing_names()}).")
            needed = imagegen.missing_for(kit)
            only_edit = [p for p in missing if p not in needed]
            if needed:
                lines.append("⚠️ Not downloaded yet: " + ", ".join(
                    f"{p.label} ({p.gb:.1f} GB)" for p in needed))
            if only_edit:
                lines.append("To edit by instruction it also needs: " + ", ".join(
                    f"{p.label} ({p.gb:.1f} GB)" for p in only_edit))
            steps = gr.update(value=kit.steps, interactive=not kit.fixed_steps,
                              info="Fixed by this model's schedule" if kit.fixed_steps
                              else "More steps: more detail, slower")
            return ("\n\n".join(lines),
                    gr.update(visible=bool(missing),
                              value=f"⬇ Download missing parts "
                                    f"({sum(p.gb for p in missing):.1f} GB)"),
                    gr.update(value=kit.size), gr.update(value=kit.size), steps,
                    gr.update(value=kit.cfg))

        def do_parts(path):
            """Outputs: info text, missing-parts button, image model list."""
            kit = imagegen.kit_of(path) if path else None
            if kit is None:
                raise gr.Error("Pick an image model first.")
            missing = imagegen.missing_parts(kit)
            yield ("⬇ Downloading " + ", ".join(p.label for p in missing) + "…",
                   gr.update(interactive=False), gr.update())
            prog = progress_mod.Progress(sum(int(p.gb * 1e9) for p in missing), len(missing))

            def work():
                for part in missing:
                    imagegen.download_part(part, prog)
            try:
                yield from _relay(progress_mod.watch(work, prog),
                                  lambda msg: (msg, gr.update(interactive=False), gr.update()))
            except Exception as e:
                gr.Warning("Downloading the parts failed: see the details.")
                yield (f"❌ Download failed: {e}", gr.update(interactive=True), gr.update())
                return
            gr.Info("✅ All parts downloaded: ready to generate.")
            info, btn = on_img_model(path)[:2]
            yield (info, btn, gr.update(choices=imagegen.installed_models(), value=path))

        def do_generate(path, prompt, negative, width, height, steps, cfg, seed, session,
                        picture=None, mode=REWORK, strength=0.6, picture2=None):
            """Outputs: status, picture, gallery, session list, Generate button, the
            "edit this picture" button."""
            ready = gr.update(value="🎨 Generate", interactive=True)
            busy = gr.update(value="⏳ Generating…", interactive=False)
            session = list(session or [])
            if not images.installed:
                gr.Warning("Set up image generation first (the button at the top).")
                yield gr.update(), gr.update(), gr.update(), session, ready, gr.update()
                return
            if not path:
                gr.Warning("Pick an image model first (download one on the Discover tab).")
                yield gr.update(), gr.update(), gr.update(), session, ready, gr.update()
                return
            editing = picture is not None and mode == EDIT
            extra = [picture2] if editing and picture2 is not None else []
            if not (prompt or "").strip():
                gr.Warning("Type what to change first." if editing else
                           "Type a prompt first: describe the picture you want.")
                yield gr.update(), gr.update(), gr.update(), session, ready, gr.update()
                return
            note = ""
            if images.swap and (engine.loaded or engine.aside):
                note = ("\n\nThe chat model is unloaded while this runs, and loads again "
                        "by itself afterwards.")
            elif engine.loaded:
                note = ("\n\nA chat model is loaded and using GPU memory, so this can be "
                        "slower. Unload it on the Chat tab to give the GPU to images.")
            first = "⏳ Starting the image engine…" if not images.running else "⏳ Starting…"
            what = ""
            if picture is not None:
                what = (" · combining your 2 pictures" if extra else
                        " · editing your picture" if editing else
                        f" · reworking your picture (strength {float(strength):.2f})")
            yield first + what + note, gr.update(), gr.update(), session, busy, gr.update()
            try:
                for ev in images.generate(path, prompt.strip(), negative, width, height,
                                          steps, cfg, seed, picture=_png_bytes(picture),
                                          mode="edit" if editing else "rework",
                                          strength=strength,
                                          more_pictures=[_png_bytes(p) for p in extra]):
                    if ev.get("done"):
                        session = [ev["image"]] + session
                        gr.Info("✅ Picture ready.")
                        yield (f"✅ Done in {ev['elapsed_s']:.0f} s · seed {ev['seed']} · "
                               f"saved as `{Path(ev['image']).name}`",
                               ev["image"], session, session, ready,
                               gr.update(visible=True))
                        return
                    pic = imagegen.preview_image(ev["preview"]) if ev.get("preview") else None
                    yield (imagegen.describe_progress(ev) + what + note,
                           pic if pic is not None else gr.update(), gr.update(), session, busy,
                           gr.update())
            except Exception as e:
                text = str(e)
                if text == "Stopped.":
                    yield "⏹ Stopped.", gr.update(), gr.update(), session, ready, gr.update()
                    return
                gr.Warning("The picture couldn't be made: see the details under Generate.")
                yield (f"❌ {text}", gr.update(), gr.update(), session, ready, gr.update())

        def _mode_updates(path, has_picture, mode, has_second=False):
            """Mode choice, strength, prompt, CFG and the picture-2 box for the current
            model and pictures."""
            kit = imagegen.kit_of(path) if path else None
            can_edit = bool(kit and kit.edit)
            if mode == EDIT and not can_edit:
                mode = REWORK
            editing = has_picture and mode == EDIT
            cfg = gr.update()
            if kit:
                cfg = gr.update(value=kit.edit_cfg if editing and kit.edit_cfg else kit.cfg)
            return (gr.update(visible=has_picture, value=mode,
                              choices=[EDIT, REWORK] if can_edit else [REWORK]),
                    gr.update(visible=has_picture and mode == REWORK),
                    gr.update(label="What to change" if editing else "Prompt",
                              placeholder=(EDIT2_HINT if has_second else EDIT_HINT)
                              if editing else PROMPT_HINT),
                    cfg, gr.update(visible=editing))

        def on_img_src(picture, path, mode, picture2=None):
            """A picture was added or removed. Outputs: mode, strength, prompt, CFG,
            picture-2 box, width, height."""
            if picture is None:
                kit = imagegen.kit_of(path) if path else None
                size = kit.size if kit else 1024
                return _mode_updates(path, False, mode) + (gr.update(value=size),
                                                           gr.update(value=size))
            w, h = _fit_size(*picture.size)
            return (_mode_updates(path, True, mode, picture2 is not None)
                    + (gr.update(value=w), gr.update(value=h)))

        def on_img_mode(mode, picture, path, picture2=None):
            """Outputs: mode, strength, prompt, CFG, picture-2 box."""
            return _mode_updates(path, picture is not None, mode, picture2 is not None)

        def use_picture(picture, path):
            """✏️ under the result: start from that picture. Outputs: the picture box and
            the mode (Edit when the model can, else Rework), the wanted mode."""
            if picture is None:
                return gr.update(), gr.update(), gr.update()
            kit = imagegen.kit_of(path) if path else None
            return picture, gr.update(value=EDIT if kit and kit.edit else REWORK), EDIT

        def saved_pictures():
            return library.saved(paths.IMAGES, library.PICTURE_EXTS)

        def do_generate_tracked(*args):
            """do_generate, plus the delete button and the shown picture's path."""
            for out in do_generate(*args):
                if isinstance(out[1], str):            # the finished picture's path
                    yield out + (gr.update(visible=True), out[1])
                else:
                    yield out + (gr.update(), gr.update())

        def generate_picture(*args):
            """Makes the picture as a job, which goes on without the page."""
            job = images.work.start("picture", do_generate_tracked(*args))
            if job is None:
                gr.Warning(BUSY)
                yield (gr.update(),) * 8
                return
            yield from job.follow()

        def follow_picture(label, session):
            """The page was opened, or is back after losing its connection: show the saved
            pictures, and the one being made. `label`: the Generate button's, which tells
            whether this page still waits for a picture. Outputs: as do_generate_tracked."""
            files = saved_pictures()
            keep = gr.update()
            waiting = str(label).startswith("⏳")
            yield (keep, keep, files if files != session else keep, files,
                   gr.update(value="🎨 Generate", interactive=True) if waiting else keep,
                   keep, keep, keep)
            job = images.work.last("picture")
            if job is not None and (job.running or waiting):
                yield from job.follow()

        def on_gallery_pick(session, evt: gr.SelectData):
            """A picture in the strip was clicked: show it above. Outputs: picture,
            path, ✏️ button, 🗑 button."""
            session = list(session or [])
            if evt.index is None or not 0 <= evt.index < len(session):
                return gr.update(), gr.update(), gr.update(), gr.update()
            path = session[evt.index]
            return path, path, gr.update(visible=True), gr.update(visible=True)

        def do_delete_picture(answer, path, session):
            """🗑 under the picture, after the browser asked. Outputs: picture, strip,
            list, path, ✏️ button, 🗑 button, status."""
            keep = (gr.update(),) * 7
            if not str(answer or "").startswith("yes"):
                return keep
            try:
                name = library.delete(path, paths.IMAGES)
            except (ValueError, OSError) as e:
                gr.Warning(f"Couldn't delete it: {e}")
                return keep
            gr.Info(f"🗑 Deleted {name}.")
            session = saved_pictures()
            shown = session[0] if session else None
            return (shown, session, session, shown or "",
                    gr.update(visible=bool(shown)), gr.update(visible=bool(shown)),
                    f"🗑 Deleted `{name}`.")

        def do_img_stop():
            if images.job_id:
                images.cancel()
                gr.Info("Stopping the picture…")
            else:
                gr.Info("Nothing is being generated.")

        mode_outs = [img_mode, img_strength, img_prompt, img_cfg, img_src2]
        setup_btn.click(do_setup, setup_answer, [setup_md, img_engine_md, setup_btn],
                        js=_ask_then(SETUP_CONFIRM_JS, 0))
        img_model_dd.change(on_img_model, img_model_dd,
                            [img_info_md, parts_btn, img_w, img_h, img_steps, img_cfg]).then(
            on_img_mode, [img_want, img_src, img_model_dd, img_src2], mode_outs)
        img_src.change(on_img_src, [img_src, img_model_dd, img_want, img_src2],
                       mode_outs + [img_w, img_h])
        img_mode.input(lambda mode: mode, img_mode, img_want, queue=False)
        img_mode.change(on_img_mode, [img_mode, img_src, img_model_dd, img_src2], mode_outs)
        img_src2.change(on_img_mode, [img_mode, img_src, img_model_dd, img_src2], mode_outs)
        use_btn.click(use_picture, [img_out, img_model_dd],
                      [img_src, img_mode, img_want])

        def on_page_open():
            """Each time a browser opens the page: show the model that's loaded now
            (e.g. one headless mode loaded from opstudio.ini, or one loaded from
            another browser). Outputs: model list, context, GPU layers, status."""
            choices = catalog.local_models()
            if not engine.loaded:
                return gr.update(choices=choices), gr.update(), gr.update(), chat_status()
            path = str(Path(engine.model_path).resolve())
            if path not in [c[1] for c in choices]:
                choices = [(Path(path).name, path)] + choices
            return (gr.update(choices=choices, value=path),
                    gr.update(value=min(max(int(engine.n_ctx), 1024), 65536)),
                    gr.update(value=engine.n_gpu_layers), chat_status())

        demo.load(on_page_open, None, [model_dd, ctx, ngl, status_md])
        demo.load(*video_load)
        video_follow(demo, wake_btn)

        def on_startup_tick():
            """Every 2 s while the startup load runs; stops itself when it's done."""
            busy = bool(startup and startup.busy)
            return on_page_open() + (gr.Timer(active=busy),)

        startup_timer.tick(on_startup_tick, None,
                           [model_dd, ctx, ngl, status_md, startup_timer])
        parts_btn.click(do_parts, img_model_dd, [img_info_md, parts_btn, img_model_dd])
        img_outs = [img_status_md, img_out, img_gallery, img_session, gen_btn, use_btn,
                    img_del_btn, img_current]
        making = gr.on(
              [gen_btn.click, img_prompt.submit], generate_picture,
              [img_model_dd, img_prompt, img_negative, img_w, img_h, img_steps, img_cfg,
               img_seed, img_session, img_src, img_mode, img_strength, img_src2],
              img_outs)
        img_gallery.select(on_gallery_pick, img_session,
                           [img_out, img_current, use_btn, img_del_btn])
        img_del_btn.click(do_delete_picture, [img_del_answer, img_current, img_session],
                          [img_out, img_gallery, img_session, img_current, use_btn,
                           img_del_btn, img_status_md],
                          js=_ask_then(delete_js("picture"), 2, picks=(0,)))
        watching = demo.load(follow_picture, [gen_btn, img_session], img_outs,
                             js=waiting_js("picture"), concurrency_limit=None)
        wake_btn.click(follow_picture, [gen_btn, img_session], img_outs,
                       cancels=[making, watching], concurrency_limit=None)
        if image_model:
            # headless with [image]: start the Image tab on the model the API serves
            # (.change then fills in its sizes and steps, as when picked by hand)
            demo.load(lambda: gr.update(choices=imagegen.installed_models(),
                                        value=image_model), None, img_model_dd)
        img_stop_btn.click(do_img_stop, None, None)

    return demo
