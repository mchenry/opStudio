"""The Video tab: text or a picture to a short video, with the image engine.

Videos are made as jobs (see jobs.py) that go on when the page is gone.

build() is called inside app.build_app's gr.Blocks, between the other tabs.
"""
import io
from pathlib import Path

import gradio as gr

from . import library, videogen, videokits
from . import progress as progress_mod

PICTURE_LABELS = {
    "none": "This model makes video from text only.",
    "optional": "Start from a picture (optional): it becomes the first frame.",
    "required": "Start picture (required): this model animates it.",
}


def _png_bytes(picture):
    if picture is None:
        return None
    buf = io.BytesIO()
    picture.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _relay(gen, wrap):
    while True:
        try:
            msg = next(gen)
        except StopIteration as stop:
            return stop.value
        yield wrap(msg)


def saved_choices():
    """(name, path) of every saved video, newest first, for the Saved videos list."""
    return [(Path(p).name, p) for p in library.saved(videogen.VIDEOS, library.VIDEO_EXTS)]


def build(images, engine):
    """images: the imagegen.ImageEngine (shared with the Image tab); engine: the
    chat engine (only to warn when a chat model holds GPU memory)."""
    from .app import BUSY, _ask_then, delete_js, waiting_js     # app imports this module
    first = videokits.KITS[0]
    with gr.Tab("Video") as vid_tab:
        gr.Markdown("Make a short video clip from a prompt, or animate a picture. "
                    "Video takes minutes, not seconds: a 2–3 second clip at 832×480 is "
                    "typical on a 10 GB GPU. It uses the image engine: set that up on the "
                    "Image tab first.")
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                vid_model = gr.Dropdown(label="Video model", choices=videogen.choices(),
                                        value=first.key)
                vid_info = gr.Markdown()
                vid_dl_btn = gr.Button("⬇ Download", visible=False)
                vid_src = gr.Image(label=PICTURE_LABELS[first.picture], type="pil",
                                   sources=["upload", "clipboard"], height=200)
                vid_prompt = gr.Textbox(
                    label="Prompt", lines=4, elem_id="ops-vid-prompt",
                    placeholder="e.g. a red fox trots through fresh snow, slow camera pan, "
                                "soft morning light")
                with gr.Accordion("More settings", open=False):
                    vid_negative = gr.Textbox(label="Negative prompt (what to avoid)",
                                              lines=2)
                    with gr.Row():
                        vid_w = gr.Slider(256, 1280, value=first.width, step=16, label="Width")
                        vid_h = gr.Slider(256, 1280, value=first.height, step=16,
                                          label="Height")
                    with gr.Row():
                        vid_frames = gr.Slider(5, 121, value=first.frames, step=4,
                                               label="Frames",
                                               info="Length = frames ÷ fps. More frames: "
                                                    "longer and slower to make")
                        vid_fps = gr.Slider(8, 30, value=first.fps, step=1, label="FPS")
                    vid_steps = gr.Slider(4, 50, value=first.steps, step=1, label="Steps",
                                          info="More steps: more detail, slower")
                    with gr.Row():
                        vid_cfg = gr.Slider(1, 10, value=first.cfg, step=0.5,
                                            label="CFG scale")
                        vid_shift = gr.Slider(1, 12, value=first.flow_shift, step=0.5,
                                              label="Flow shift")
                    vid_seed = gr.Number(value=-1, precision=0,
                                         label="Seed (-1 = random; reuse one to repeat a clip)")
                with gr.Row():
                    vid_gen_btn = gr.Button("🎬 Generate", variant="primary",
                                            elem_id="ops-vid-gen")
                    vid_stop_btn = gr.Button("Stop")
                vid_status = gr.Markdown()
            with gr.Column(scale=2):
                vid_preview = gr.Image(label="Preview while it works", type="pil",
                                       interactive=False, height=300, visible=False)
                vid_out = gr.Video(label="Video", interactive=False, height=480,
                                   autoplay=True, loop=True)
                with gr.Row():
                    vid_saved = gr.Dropdown(label="Saved videos, newest first",
                                            choices=saved_choices(), value=None, scale=3)
                    vid_del_btn = gr.Button("🗑 Delete this video", size="sm",
                                            variant="stop", visible=False, scale=1)
                gr.Markdown(f"Videos are saved in `{videogen.VIDEOS}`")
        vid_current = gr.Textbox(visible=False)      # path of the video shown
        vid_del_answer = gr.Textbox(visible=False)

    # ----- handlers -----

    def on_model(key, picture):
        """Outputs: info, download button, picture box, and every setting."""
        kit = videokits.by_key(key)
        if kit is None:
            return (("",) + (gr.update(),) * 11)
        need = videogen.missing_gb(kit)
        lines = [f"**{kit.name}** · sd.cpp recipe `{kit.recipe}`", kit.note]
        if need:
            what = ([f"the model ({kit.gb:.1f} GB)"] if not videogen.is_downloaded(kit)
                    else []) + [f"{p.label} ({p.gb:.1f} GB)" for p in
                                videogen.missing_parts(kit)]
            lines.append("⚠️ Not downloaded yet: " + ", ".join(what))
        else:
            lines.append("✅ Downloaded: ready to generate.")
        if picture is not None and kit.picture != "none":
            w, h = videogen.fit_size(kit, *picture.size)
        else:
            w, h = kit.width, kit.height
        return ("\n\n".join(lines),
                gr.update(visible=need > 0, value=f"⬇ Download ({need:.1f} GB)",
                          interactive=True),
                gr.update(label=PICTURE_LABELS[kit.picture],
                          interactive=kit.picture != "none",
                          value=None if kit.picture == "none" else picture),
                gr.update(value=w, step=kit.size_multiple),
                gr.update(value=h, step=kit.size_multiple),
                gr.update(value=kit.frames), gr.update(value=kit.fps),
                gr.update(value=kit.steps), gr.update(value=kit.cfg),
                gr.update(value=kit.flow_shift),
                gr.update(placeholder="e.g. the fox turns its head and the snow starts to "
                                      "fall" if kit.picture == "required" else
                          "e.g. a red fox trots through fresh snow, slow camera pan, "
                          "soft morning light"),
                gr.update())

    def on_picture(picture, key):
        """Match the video's shape to the picture. Outputs: width, height."""
        kit = videokits.by_key(key)
        if kit is None or picture is None or kit.picture == "none":
            return gr.update(), gr.update()
        w, h = videogen.fit_size(kit, *picture.size)
        return gr.update(value=w), gr.update(value=h)

    def do_download(key):
        """Outputs: info, download button, model list."""
        kit = videokits.by_key(key)
        if kit is None:
            raise gr.Error("Pick a video model first.")
        total, files = videogen.download_bytes(kit)
        prog = progress_mod.Progress(total, files)
        busy = gr.update(value="⏳ Downloading…", interactive=False)
        yield f"⬇ Downloading {kit.name}…", busy, gr.update()
        try:
            yield from _relay(progress_mod.watch(lambda: videogen.download(kit, prog), prog,
                                                 f"Downloading {kit.name}"),
                              lambda msg: (msg, busy, gr.update()))
        except Exception as e:
            gr.Warning("The download failed: see the details.")
            yield (f"❌ Download failed: {e}",
                   gr.update(value="⬇ Try the download again", interactive=True), gr.update())
            return
        gr.Info(f"✅ {kit.name} is ready.")
        info, btn = on_model(key, None)[:2]
        yield info, btn, gr.update(choices=videogen.choices(), value=key)

    def do_generate(key, picture, prompt, negative, w, h, frames, fps, steps, cfg, shift,
                    seed):
        """Outputs: status, preview, video, Generate button."""
        ready = gr.update(value="🎬 Generate", interactive=True)
        busy = gr.update(value="⏳ Generating…", interactive=False)
        kit = videokits.by_key(key)
        if not images.installed:
            gr.Warning("Set up the image engine first: the button on the Image tab.")
            yield gr.update(), gr.update(), gr.update(), ready
            return
        if kit is None:
            gr.Warning("Pick a video model first.")
            yield gr.update(), gr.update(), gr.update(), ready
            return
        if not videogen.ready(kit):
            gr.Warning(f"Download {kit.name} first (the Download button).")
            yield gr.update(), gr.update(), gr.update(), ready
            return
        if not (prompt or "").strip():
            gr.Warning("Type a prompt first: describe the video you want.")
            yield gr.update(), gr.update(), gr.update(), ready
            return
        if images.job_id:
            gr.Warning("The engine is busy with another picture or video: wait for it, "
                       "or press Stop.")
            yield gr.update(), gr.update(), gr.update(), ready
            return
        use_pic = picture if kit.picture != "none" else None
        note = ""
        if images.swap and (engine.loaded or engine.aside):
            note = ("\n\nThe chat model is unloaded while this runs, and loads again by "
                    "itself afterwards.")
        elif getattr(engine, "loaded", False):
            note = ("\n\nA chat model is loaded and using GPU memory, so this will be "
                    "slower. Unload it on the Chat tab to give the GPU to video.")
        n = videogen.align_frames(frames)
        what = f" · {n} frames, {n / max(int(fps), 1):.1f} s" + (
            " · from your picture" if use_pic is not None else "")
        start = "⏳ Starting the engine…" if not images.running else "⏳ Starting…"
        yield start + what + note, gr.update(visible=True, value=None), gr.update(), busy
        try:
            for ev in videogen.generate(images, kit, prompt.strip(), negative, w, h, frames,
                                        fps, steps, cfg, shift, seed,
                                        picture=_png_bytes(use_pic)):
                if ev.get("done"):
                    gr.Info("✅ Video ready.")
                    yield (f"✅ Done in {ev['elapsed_s'] / 60:.1f} min · seed {ev['seed']} · "
                           f"saved as `{Path(ev['video']).name}`",
                           gr.update(visible=False), ev["video"], ready)
                    return
                pic = videogen.imagegen.preview_image(ev["preview"]) \
                    if ev.get("preview") else None
                yield (videogen.describe_progress(ev) + what + note,
                       pic if pic is not None else gr.update(), gr.update(), busy)
        except Exception as e:
            text = str(e)
            if text == "Stopped.":
                yield "⏹ Stopped.", gr.update(visible=False), gr.update(), ready
                return
            gr.Warning("The video couldn't be made: see the details under Generate.")
            yield f"❌ {text}", gr.update(visible=False), gr.update(), ready

    def do_generate_tracked(*args):
        """do_generate, plus the Saved videos list, the shown path and 🗑."""
        for out in do_generate(*args):
            if isinstance(out[2], str):                # the finished video's path
                yield out + (gr.update(choices=saved_choices(), value=out[2]), out[2],
                             gr.update(visible=True))
            else:
                yield out + (gr.update(), gr.update(), gr.update())

    def generate_video(*args):
        """Makes the video as a job, which goes on without the page."""
        job = images.work.start("video", do_generate_tracked(*args))
        if job is None:
            gr.Warning(BUSY)
            yield (gr.update(),) * 7
            return
        yield from job.follow()

    def follow_video(label):
        """The page was opened, or is back after losing its connection: show the video
        being made. `label`: the Generate button's, which tells whether this page still
        waits for one. Outputs: as do_generate_tracked."""
        keep = gr.update()
        waiting = str(label).startswith("⏳")
        yield (keep, gr.update(visible=False) if waiting else keep, keep,
               gr.update(value="🎬 Generate", interactive=True) if waiting else keep,
               gr.update(choices=saved_choices()), keep, keep)
        job = images.work.last("video")
        if job is not None and (job.running or waiting):
            yield from job.follow()

    def on_saved_pick(path):
        """A saved video was chosen. Outputs: video, path, 🗑."""
        if not path:
            return None, "", gr.update(visible=False)
        return path, path, gr.update(visible=True)

    def do_delete(answer, path):
        """🗑 after the browser asked. Outputs: video, list, path, 🗑, status."""
        if not str(answer or "").startswith("yes"):
            return (gr.update(),) * 5
        try:
            name = library.delete(path, videogen.VIDEOS)
        except (ValueError, OSError) as e:
            gr.Warning(f"Couldn't delete it: {e}")
            return (gr.update(),) * 5
        gr.Info(f"🗑 Deleted {name}.")
        return (None, gr.update(choices=saved_choices(), value=None), "",
                gr.update(visible=False), f"🗑 Deleted `{name}`.")

    def do_stop():
        if images.job_id:
            images.cancel()
            gr.Info("Stopping…")
        else:
            gr.Info("Nothing is being generated.")

    settings = [vid_w, vid_h, vid_frames, vid_fps, vid_steps, vid_cfg, vid_shift]
    model_outputs = [vid_info, vid_dl_btn, vid_src] + settings + [vid_prompt, vid_status]
    vid_model.change(on_model, [vid_model, vid_src], model_outputs)
    vid_src.change(on_picture, [vid_src, vid_model], [vid_w, vid_h])
    vid_dl_btn.click(do_download, vid_model, [vid_info, vid_dl_btn, vid_model])
    vid_outs = [vid_status, vid_preview, vid_out, vid_gen_btn, vid_saved, vid_current,
                vid_del_btn]
    making = gr.on(
          [vid_gen_btn.click, vid_prompt.submit], generate_video,
          [vid_model, vid_src, vid_prompt, vid_negative] + settings + [vid_seed],
          vid_outs)
    vid_stop_btn.click(do_stop, None, None)
    vid_saved.input(on_saved_pick, vid_saved, [vid_out, vid_current, vid_del_btn])
    vid_del_btn.click(do_delete, [vid_del_answer, vid_current],
                      [vid_out, vid_saved, vid_current, vid_del_btn, vid_status],
                      js=_ask_then(delete_js("video"), 1, picks=(0,)))

    def on_page_open(key, picture):
        """Fresh download states each time the page or the Video tab opens; first moves
        any video files the Discover tab saved among the chat models. Outputs: model
        list, then what on_model sets, then the saved videos."""
        moved = videogen.adopt()
        if moved:
            gr.Info(f"Found {len(moved)} video model file(s) among the chat models and "
                    f"moved them to the video models folder: {', '.join(moved)}")
        return ((gr.update(choices=videogen.choices()),) + on_model(key, picture)
                + (gr.update(choices=saved_choices()),))

    open_outputs = [vid_model] + model_outputs + [vid_saved]
    vid_tab.select(on_page_open, [vid_model, vid_src], open_outputs)

    def follow(demo, wake_btn):
        """Wire follow_video to the page opening and coming back."""
        watching = demo.load(follow_video, vid_gen_btn, vid_outs,
                             js=waiting_js("video"), concurrency_limit=None)
        wake_btn.click(follow_video, vid_gen_btn, vid_outs, cancels=[making, watching],
                       concurrency_limit=None)

    # For the caller: demo.load(fn, inputs, outputs), and follow(demo, wake_btn).
    return (on_page_open, [vid_model, vid_src], open_outputs), follow
