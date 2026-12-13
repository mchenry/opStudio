# opStudio

A small, LM Studio–style app for running open-weight language models locally,
written in Python. Built for a Windows 11 PC with an NVIDIA GPU (developed with
an RTX 3080 in mind), and it also runs on macOS/Linux.

- **Discover:** search Hugging Face for GGUF models. One table lists them with the
  best file for your GPU, its size and a 🟢/🟡/🔴 "fits in your VRAM" estimate;
  click a row to download it.
- **Chat:** load a model onto the GPU, chat with streaming replies,
  tokens/second stats, collapsible "thinking" for reasoning models, a system
  prompt, and sampling settings.
- **Images:** with a vision model (Gemma 3, Qwen-VL, Mistral Small…) downloaded
  together with its `mmproj` vision projector, attach or paste images in the
  message box and ask about them. Models that can see are marked 🖼.
- **Image generation:** an Image tab that paints pictures from a prompt with
  stable-diffusion.cpp (Qwen-Image 2.1, Z-Image, FLUX.1), with a live preview. It
  can also rework a picture you give it, or edit it by instruction ("make the sky
  stormy") with Qwen-Image 2.1 or FLUX.1 Kontext.
- **History:** every conversation is saved as JSON in `chats/` (images in
  `chats/images/`) and can be reopened.
- **Local API:** while a model is loaded, an OpenAI-compatible endpoint runs at
  `http://127.0.0.1:8081/v1`, so other scripts and tools can use the same model.

## Setup (Windows)

Prerequisites: Python 3.10–3.12 from python.org (tick "Add python.exe to PATH")
and a current NVIDIA driver.

**Quickest:** double-click `opStudio.bat`. The first time it runs setup (in a
window, so you can see progress), then starts opStudio **without a console
window**; after that it just starts it. It also creates an **`opStudio`
shortcut** in the folder, which starts it with no window flash at all; copy it
to your Desktop or Start menu if you like.

Without a console window:
- stop opStudio with the **⏻ Quit opStudio** button at the top of the page
  (closing the browser tab leaves it running in the background);
- launching it again while it's running just reopens the browser tab;
- output goes to `logs\opstudio.log`, and startup errors appear in a pop-up.
- if it ever gets stuck in the background, double-click `stop-opStudio.bat`.

`start.bat` still runs it in a console window, which is handy for troubleshooting.

Or do the two steps yourself:

```bat
setup.bat
```

This creates `.venv`, installs the packages in `requirements.txt`, and downloads
the latest official llama.cpp CUDA 12 build into `bin\llama.cpp\` (about 500 MB
with the CUDA runtime). Then:

```bat
start.bat
```

A browser tab opens at <http://127.0.0.1:7860>. Go to **Discover**, search for
something like `qwen3 8b`, click a row (opStudio picks the best file for your
GPU), download it, then **Load** it on the **Chat** tab.

**To make pictures** (full guide: [Generating images](#generating-images)):

1. **Image** tab → **⬇ Set up image generation** → **OK**. Once only; about 1 GB.
2. **Discover** → search `qwen-image-2.1-turbo` → click the 🎨 row (unsloth's is a
   good choice) → **⬇ Download** → **OK**. About 13 GB with the parts it needs.
3. If a chat model is loaded, **Unload** it on the **Chat** tab to free the GPU.
4. **Image** tab → pick the model → type a prompt → **🎨 Generate**. Pictures are
   saved in `images\`.
5. To change a picture, upload it in **Start from a picture** (or press **✏️** under
   one you made), choose **Edit it as instructed**, type what to change, and
   **🎨 Generate**. See [Editing and reworking a picture](#editing-and-reworking-a-picture).

Update llama.cpp later with `setup.bat --force`.

## Setup (macOS / Linux)

```bash
brew install llama.cpp        # macOS; on Linux build llama.cpp with CUDA
./setup.sh
./start.sh
```

## How it works

| File | Role |
|---|---|
| `opstudio/app.py` | Gradio UI: Chat, Image and Discover tabs |
| `opstudio/engine.py` | Starts/stops `llama-server` and streams replies from it; optional in-process `llama-cpp-python` backend |
| `opstudio/catalog.py` | Hugging Face search, quantization listing, downloads, local model library |
| `opstudio/hardware.py` | GPU detection via `nvidia-smi` and the VRAM-fit estimate |
| `opstudio/chats.py` | Saving and loading conversations |
| `opstudio/fetch_llama.py` | Downloads the official llama.cpp Windows build |
| `opstudio/imagegen.py` | Starts `sd-server`, sends image jobs, streams progress and previews; image model library |
| `opstudio/imagekits.py` | The image model families opStudio can run and the companion files each needs |
| `opstudio/fetch_sd.py` | Downloads the official stable-diffusion.cpp build for this computer |
| `opstudio/version.py` | The running version (git commit and a code fingerprint) for the header and the launcher |
| `opstudio/winjob.py` | Windows: ties the engines to opStudio so they stop when it does |

**Why llama-server instead of llama-cpp-python by default?** Official llama.cpp
releases include prebuilt Windows CUDA binaries for every version, so new model
architectures work immediately and nothing needs compiling. Prebuilt CUDA wheels
of `llama-cpp-python` tend to lag behind, and building it on Windows needs Visual
Studio and the CUDA toolkit. Running the engine as a separate process also means
unloading a model always frees its VRAM. LM Studio works the same way.

To use the in-process backend instead, install a CUDA build of
`llama-cpp-python` into `.venv` and start with `start.bat --backend python`.

## Options

```
start.bat --port 7861          UI port (default 7860)
start.bat --api-port 8082      local API port (default 8081)
start.bat --image-port 8092    image engine port (default 8091)
start.bat --host 0.0.0.0       expose the UI on your network (no login — be careful)
start.bat --backend python     use llama-cpp-python in-process
start.bat --no-browser
```

opStudio opens in dark mode. For light mode, add `?__theme=light` to the address
(e.g. <http://127.0.0.1:7860/?__theme=light>).

Environment variables:
- `OPSTUDIO_MODELS`: store models somewhere else (e.g. a bigger drive).
- `OPSTUDIO_IMAGE_MODELS`: the same for image models.
- `HF_TOKEN`: Hugging Face token for gated models (Llama, Gemma); accept the
  model's license on huggingface.co first.

## Fitting models on a 10 GB card

The fit badge is an estimate: model file size plus KV cache (grows with context
length) plus overhead, compared with total VRAM minus ~0.8 GB for Windows.

- 7–9B at Q4_K_M–Q6_K: comfortable, fast.
- 12–14B at Q4_K_M: fits with moderate context (8k).
- Bigger: lower **GPU layers** so part of the model runs on the CPU; it works but
  slows down a lot. Mixture-of-experts models (e.g. 30B with ~3B active) tolerate
  this best.
- If loading fails with an out-of-memory error, reduce context length first.

## Model info and the safety tile

Every model, in search results, on the Discover tab and on the Chat tab, shows:

- **Who made it** (e.g. Qwen (Alibaba), Google, Meta), taken from the repo's listed
  base model, and who **packaged** it if that's someone else (e.g. unsloth).
- **What type** it is: Text, Vision (reads images), Image generation/editing,
  Embeddings, Speech. opStudio runs Text and Vision models on the Chat tab and the
  image-generation families listed under *Generating images* on the Image tab;
  other types are labelled "can't run this type yet".
- A **🛡 safety tile** rating where the model came from:
  - ✅ **Trusted source:** published by the maker, or a straight conversion of the
    maker's original by a well-known converter.
  - ⚠️ **Review:** unknown uploader, a community fine-tune or merge, no listed base
    model, or few downloads.
  - ⛔ **Caution:** safety training removed ("abliterated", "uncensored"…), or
    Hugging Face's security scanner flagged files.

  The card lists the reasons, plus the license (non-commercial and custom
  licenses are called out). The tile is about provenance, not a guarantee of
  behaviour. The lists of makers, trusted converters and red-flag words are in
  `opstudio/modelinfo.py` and are easy to edit.

Model info is saved as `opstudio-meta.json` next to each download, so the Chat
tab can show it offline. Models downloaded before this feature get their info
fetched the first time you select them.

By default the Discover tab shows **only ✅ trusted sources**; untick
“Show only trusted sources” to see everything, with its rating.

## Chatting about images

1. On **Discover**, search for a vision model, e.g. `gemma-3 12b` or `qwen2.5-vl 7b`.
   Vision repos show a **🖼 Also download the vision projector** checkbox; leave it
   ticked and download.
   (Already have the model? Download again with the projector selected; the model
   file itself won't be re-downloaded.)
2. On **Chat**, the model shows 🖼 in the list. **Load** it; the status line confirms
   "Images enabled".
3. Attach images with the paperclip in the message box (or paste/drag them in), add
   a question, press Enter.

Images are downscaled to 1024 px on the long side before they're sent, because
each image costs many tokens of context. The projector adds 0.5–1.5 GB of VRAM,
which the fit estimate includes. Image input needs the default llama.cpp server
backend (not `--backend python`).

## Generating images

The **Image** tab paints pictures from a text prompt with
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), a sibling
project of llama.cpp. opStudio runs its `sd-server` the same way it runs
`llama-server`: as a separate process, local only, started the first time you
press Generate and stopped when you quit.

### Your first picture (step by step)

The example uses Qwen-Image 2.1 Turbo, which fits a 10 GB card and is fast.

1. **Install the image engine (once).**
   - Open the **Image** tab and press **⬇ Set up image generation**.
   - A dialog says what will be downloaded; press **OK**.
   - opStudio downloads the official stable-diffusion.cpp build for your computer
     into `bin\sd.cpp\`. A bar under the button shows how far along it is:
     - Windows with an NVIDIA GPU: the CUDA 12 build (about 1 GB with its CUDA runtime).
     - Linux: Vulkan. Apple Silicon: Metal (about 50 MB). Otherwise: a CPU build.
   - When it's done, the button disappears and the top of the tab shows the engine
     version. To update it later, run `python -m opstudio.fetch_sd --force`.
2. **Download an image model.**
   - Open **Discover** and search for `qwen-image-2.1-turbo`.
   - Image models opStudio can run show **🎨** next to the best file, e.g.
     `Q8_0 🎨`, and a size such as `7.1 GB + 5.7 GB parts`.
   - Click the row (unsloth's `Qwen-Image-2.1-Turbo-GGUF` is a good choice). The card
     shows the model's info and safety rating.
   - Press **⬇ Download Q8_0 (… + … parts)**. The dialog lists the extra parts it
     will fetch; press **OK**. A bar under the button shows the percentage, speed
     and time left, and which file it's on; you can use the other tabs meanwhile.
   - An image GGUF holds only the diffusion model. It also needs a **text encoder**
     (reads your prompt) and a **VAE** (turns the result into pixels), which
     opStudio downloads with it. For this model that's about 13 GB in total.
     Parts are shared by models of the same family, so they download only once.
   - Not finding it? Untick **Show only trusted sources** on Discover.
3. **Pick the model.**
   - Back on the **Image** tab (next to Chat), choose it in **Image model**. A model
     you just downloaded is already selected.
   - The line below names the family, and opStudio sets that family's size, steps
     and CFG. If it says parts are missing (e.g. an interrupted download), press
     **⬇ Download missing parts**.
4. **Free the GPU (recommended).** If a chat model is loaded, press **Unload** on
   the **Chat** tab. Both work at once, but pictures come out slower and may run
   out of memory.
5. **Write a prompt and generate.**
   - Type a description in **Prompt**, e.g. *a watercolor fox in a snowy forest at
     dawn*, and press **🎨 Generate** (or Enter).
   - The first picture takes longer, because the engine starts and loads the model.
   - The status shows each stage ("Painting · step 4 of 8") and a live preview.
   - **Stop** cancels the picture in progress.
6. **Find your pictures.** The finished picture appears large, and in the
   **This session** gallery below. Every picture is saved as a PNG in `images\`,
   named with the time and seed, e.g. `20261213-142501-seed123456.png`.

### Settings

Open **More settings** to change:

- **Negative prompt:** things to keep out of the picture, e.g. *blurry, text,
  watermark*.
- **Width / Height:** 1024 × 1024 by default, in steps of 64. Larger pictures need
  more memory and time.
- **Steps:** more steps add detail but take longer. Turbo models use a fixed number
  (the slider is locked).
- **CFG scale:** how strictly to follow the prompt. The families below want 1;
  opStudio sets the right default when you pick a model.
- **Seed:** −1 picks a random one. The status line and file name show the seed used;
  type it back in with the same prompt and settings to repeat a picture, or change
  the prompt slightly to make variations.

### Editing and reworking a picture

Upload a picture in **Start from a picture** (drag a file in, or paste one), or
press **✏️ Edit or rework this picture** under one you just made. Then choose what
to do with it:

- **Edit it as instructed:** say what to change and the rest stays as it was, e.g.
  *make the sky stormy*, *remove the cup on the table*, *change the sign to say
  OPEN*, *turn it into a pencil sketch*. The prompt box becomes **What to change**.
  Works with Qwen-Image 2.1 (Turbo too) and FLUX.1 Kontext.
- **Rework it:** repaint the picture in the prompt's direction, e.g. *as a
  watercolor*, *at night*. **Strength** sets how much changes: around 0.3 stays
  close to the picture, 0.6 (the default) changes style and details, 0.9 keeps
  little more than the layout. Works with every family.

Width and height are set from the picture's shape (about 1 megapixel), and the
result goes to the gallery and `images\` like any other picture. To keep editing,
press ✏️ under the new picture. Remove the picture (✕ on the box) to go back to
painting from a prompt.

Qwen-Image 2.1 needs one extra part to look at the picture it edits: the
**Qwen3-VL vision projector** (1.2 GB). New downloads include it; if you
downloaded a Qwen-Image model earlier, the Image tab lists it under "To edit by
instruction it also needs", and **⬇ Download missing parts** fetches it.

### Supported families

| Family | Text encoder + VAE (downloaded automatically) | Edits by instruction | Notes |
|---|---|---|---|
| Qwen-Image 2.1 Turbo | Qwen3-VL-8B (5.0 GB) + Qwen-Image 2.1 VAE (0.7 GB) + vision projector (1.2 GB) | ✏️ yes | Fixed 8 steps, fast |
| Qwen-Image 2.1 | the same | ✏️ yes | 20 steps by default; edits at CFG 6 |
| FLUX.1 Kontext dev | CLIP-L (0.25 GB) + T5-XXL (9.8 GB) + FLUX VAE (0.3 GB) | ✏️ yes | Made for editing, e.g. `QuantStack/FLUX.1-Kontext-dev-GGUF` (Q4_K_M 6.9 GB); T5 runs from system RAM |
| Z-Image Turbo | Qwen3-4B (2.5 GB) + FLUX VAE (0.3 GB) | rework only | 9 steps, small and quick |
| FLUX.1 schnell / dev | CLIP-L (0.25 GB) + T5-XXL (9.8 GB) + FLUX VAE | rework only | T5 runs from system RAM |

Image models live in `image-models\` (sorted into the `diffusion_models`,
`text_encoders` and `vae` folders sd-server expects), separate from chat models.
sd-server keeps parts it isn't using in system RAM (`--offload-to-cpu`), so a
Qwen-Image Q8_0 file works on a 10 GB card, and it frees its memory after 10 idle
minutes. If a chat model is loaded it shares the GPU and pictures come out slower:
unload it on the Chat tab first. Other families, and other editing models such as
Qwen-Image-Edit (Qwen-Image 2.1 edits by itself), show as "can't run yet"; the list
is `KITS` in `opstudio/imagekits.py`, which names the sd-server recipe for each
family.

## Troubleshooting

- **Load failed:** the message shows the end of `logs\llama-server.log`, which has
  the full llama.cpp output.
- **"No inference engine found":** run `setup.bat` (or `setup.bat --force`).
- **Port in use:** another opStudio or LM Studio server is running; use `--api-port`
  (or `--image-port` for the image engine).
- **A picture fails:** the message shows the end of `logs\sd-server.log`. Out of
  memory: unload the chat model, pick a smaller quantization, or lower the size.
- **Still seeing an old version after `git pull`:** the page header shows the
  version that's running (e.g. `version 3bf84cb`). Starting opStudio while an older
  copy is running asks whether to stop it and start the new one.
- **opStudio seems stuck, `git pull` fails, or a folder can't be deleted because
  it's in use:** double-click **`stop-opStudio.bat`** in the opStudio folder. It
  ends opStudio (found by its command line, since windowless it's just
  `pythonw.exe`, hidden under "Background processes" in Task Manager) and any
  `llama-server` / `sd-server` running from opStudio's `bin` folder, then checks
  opStudio's ports and tells you if anything is still using them. It never ends
  other programs. To do it by hand, find the process on the port and end it:

  ```bat
  netstat -ano | findstr :7860
  taskkill /f /t /pid NUMBER
  ```

  On Windows the engines are tied to opStudio, so they stop when it does, even
  if it crashes or is ended from Task Manager.
