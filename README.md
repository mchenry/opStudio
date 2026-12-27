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
- **Video generation:** a Video tab that makes short clips from a prompt, or
  animates a picture, with Wan 2.1 / 2.2 on the same engine as images.
- **History:** every conversation is saved as JSON in `chats/` (images in
  `chats/images/`) and can be reopened.
- **Local API:** while a model is loaded, an OpenAI-compatible endpoint runs at
  `http://127.0.0.1:8081/v1`, so other scripts and tools can use the same model.
- **Headless mode:** no browser window: `headless.bat` loads the model named in
  `opstudio.ini` and serves that local API, and optionally the opStudio page for
  browsers on other computers, behind a login (see [Headless mode](#headless-mode)).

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
   **🎨 Generate**. To combine two pictures, add the second under **Picture 2**.
   See [Editing and reworking a picture](#editing-and-reworking-a-picture).

**To run headless** (no browser window; full guide: [Headless mode](#headless-mode)):

1. Double-click **`headless.bat`** once: it creates `opstudio.ini` and stops.
2. Open `opstudio.ini` in Notepad and set `model =` to a model you've downloaded
   (e.g. `Qwen3-8B-Q4_K_M.gguf`) or a Hugging Face repo (e.g.
   `unsloth/Qwen3-8B-GGUF`, downloaded first). Save it.
3. Double-click **`headless.bat`** again. When it says **✅ Serving**, the API is at
   `http://127.0.0.1:8081/v1`.
4. To use opStudio from a browser on another computer, also set `page = network`
   and a `password =` (8+ characters) under `[ui]`, start it again, and open the
   `http://192.168…:7860` address it prints. See
   [Using the page from another computer](#using-the-page-from-another-computer).
5. To run it with no window, so you can close the terminal, use
   **`headless-background.bat`** instead; stop it with `stop-opStudio.bat`. See
   [Running headless in the background](#running-headless-in-the-background).
5. Stop it with Ctrl+C in its window, or `stop-opStudio.bat`.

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
| `opstudio/jobs.py` | Runs replies, pictures and videos on their own, so they go on when the page is gone |
| `opstudio/imagegen.py` | Starts `sd-server`, sends image jobs, streams progress and previews; image model library |
| `opstudio/imagekits.py` | The image model families opStudio can run and the companion files each needs |
| `opstudio/library.py` | Lists saved pictures and videos; deletes one (only inside `images\` or `videos\`) |
| `opstudio/fetch_sd.py` | Downloads the official stable-diffusion.cpp build for this computer |
| `opstudio/headless.py` | Headless mode: finds (or downloads) the models in `opstudio.ini`, loads them, serves the APIs |
| `opstudio/tray.py` | The icon near the clock while headless runs in the background (Windows) |
| `opstudio/imageapi.py` | Headless mode's OpenAI-compatible images API, in front of the image engine |
| `opstudio/config.py` | Reads `opstudio.ini` (template: `opstudio.example.ini`) |
| `opstudio/startup.py` | The normal app's model load at start, from `opstudio.ini` |
| `opstudio/tls.py` | HTTPS for the network page: makes and renews its certificate |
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
start.bat --host 0.0.0.0       expose the UI on your network over HTTPS (no login — be careful)
start.bat --https no           with --host 0.0.0.0: plain http instead
start.bat --backend python     use llama-cpp-python in-process
start.bat --no-browser
start.bat --headless           no browser page: serve the API only (see Headless mode)
start.bat --headless --config other.ini   use another settings file
```

opStudio opens in dark mode. For light mode, add `?__theme=light` to the address
(e.g. <http://127.0.0.1:7860/?__theme=light>).

Environment variables:
- `OPSTUDIO_MODELS`: store models somewhere else (e.g. a bigger drive).
- `OPSTUDIO_IMAGE_MODELS`: the same for image models.
- `HF_TOKEN`: Hugging Face token for gated models (Llama, Gemma); accept the
  model's license on huggingface.co first.

## Headless mode

Headless mode runs opStudio without opening a browser: it loads one chat model and
serves the OpenAI-compatible API at `http://127.0.0.1:8081/v1`, for scripts and
other programs on this computer. It can serve an image model too, or instead, on an
OpenAI-compatible images API ([below](#serving-an-image-model)). It can also serve
the opStudio page, with those models already loaded, so you can use it from a browser on another computer
([below](#using-the-page-from-another-computer)). Which model, and how, comes from
a settings file, `opstudio.ini`, in the opStudio folder.

1. **Double-click `headless.bat`** (or run `start.bat --headless`). The first time,
   it creates `opstudio.ini` from the commented template (`opstudio.example.ini`)
   and stops.
2. **Open `opstudio.ini` in Notepad** and fill in `model =`. It can be:
   - the file name of a model you've downloaded on Discover:
     `model = Qwen3-8B-Q4_K_M.gguf`
   - the full path to a `.gguf` file: `model = D:\models\my-model.gguf`
   - a Hugging Face repo: `model = unsloth/Qwen3-8B-GGUF`. If it isn't downloaded
     yet, headless mode downloads it first, picking the best file for your GPU as
     Discover does. To choose the file yourself, add
     `file = Qwen3-8B-Q4_K_M.gguf`.

   The other settings are optional:

   ```ini
   [model]
   model = unsloth/Qwen3-8B-GGUF
   context = 8192        # tokens the model can see; more needs more GPU memory
   gpu_layers = -1       # -1 = all on the GPU; lower it if the model doesn't fit
   vision = yes          # also load the vision projector, if the model has one

   [server]
   api_port = 8081       # http://127.0.0.1:8081/v1
   ```
3. **Save it and double-click `headless.bat` again.** A console window shows the
   model loading, then:

   ```
   ✅ Serving Qwen3-8B-Q4_K_M.gguf
      OpenAI-compatible API: http://127.0.0.1:8081/v1  (this computer only; any model name works)
   ```
4. **Use the API** from any OpenAI-compatible tool or library (any model name and
   API key are accepted), or try it from a Command Prompt:

   ```bat
   curl http://127.0.0.1:8081/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}"
   ```
5. **Stop it** with Ctrl+C in its window, or by closing the window, or with
   `stop-opStudio.bat`.

Notes:
- The API only listens on this computer (127.0.0.1); nothing is reachable from the
  network.
- Headless mode and the normal opStudio use the same API port, so run one at a time
  (or give headless mode another `api_port`). If the port is busy, it says so and
  stops.
- `opstudio.ini` is yours: it's not in git, so pulling updates never changes it.
- The normal opStudio uses `opstudio.ini` too ([below](#loading-a-model-at-start)).
- `[model]` is for chat models (Text and Vision); image models go under `[image]`
  ([next](#serving-an-image-model)). Video models can't be served headless.

### Running headless in the background

`headless.bat` runs in its console window, and closing the window stops it. To
keep it running with no window, so you can close the terminal (or start it and
walk away), double-click **`headless-background.bat`** instead, once
`opstudio.ini` is filled in:

- It starts headless mode with `pythonw`, which has no window, and returns at
  once: close the terminal whenever you like.
- An **icon near the clock** (the notification area) shows it's running. Its dot is
  green when ready, amber while loading or making a picture or video, and red when
  something failed; hover over it for details. Windows 11 may hide it behind the
  **^** arrow: drag it out to keep it in view.
- **Right-click the icon** to open the page, copy the page's, chat API's or images
  API's address (those that are on in `opstudio.ini`), open the log, or quit.
- A notification says when the models are loaded. If it can't start (no model set, a
  port in use, a model that won't load), a pop-up says why.
- The icon needs the `pystray` package: after updating from an older opStudio, run
  `setup.bat` once more. Without it, a pop-up says when it's running and where.
- Everything it would have printed goes to **`logs\headless.log`**: look there for
  download progress, the addresses, and errors.
- **Stop it** with **Quit opStudio** in the icon's menu, **⏻ Quit** on the page if
  `page` is on, or **`stop-opStudio.bat`** (the icon may then linger until the mouse
  passes over it). It stops llama-server and sd-server with it.
- It keeps running until you stop it, sign out, or restart Windows; it doesn't
  start again by itself after a restart.

### Serving an image model

Put an image model under `[image]` in `opstudio.ini`, with or without a chat model
under `[model]`:

```ini
[image]
model = unsloth/Qwen-Image-2.1-Turbo-GGUF   # or a downloaded file name, or a path
file =                                      # optional: which file of the repo
api_port = 8082                             # http://127.0.0.1:8082/v1
```

Any model the Image tab runs works (see [Supported families](#supported-families)). An
image model under `[model]` works too, when `[image]` is empty: it's served as the
image model. The first time, headless mode sets up the image engine
(stable-diffusion.cpp) and downloads the model and its parts if they aren't here
yet. Then:

```
✅ Serving Qwen-Image-2.1-Turbo-Q4_K_M.gguf (Qwen-Image 2.1 Turbo)
   OpenAI-compatible images API: http://127.0.0.1:8082/v1  (this computer only)
```

- **Make a picture:** `POST /v1/images/generations` with `prompt`, and optionally
  `size` (`"1024x768"`; rounded to what the model needs), `n` (1 to 4) and
  `response_format` (`b64_json`, the default, or `url`, which gives a `data:` URL).
  The answer is OpenAI's: `{"data": [{"b64_json": "…"}]}`.

  ```bat
  curl http://127.0.0.1:8082/v1/images/generations -H "Content-Type: application/json" -d "{\"prompt\":\"a red fox in the snow\",\"size\":\"1024x1024\"}"
  ```
- **Change a picture:** `POST /v1/images/edits` with `prompt` and `image`, as a
  form upload (what OpenAI's libraries send; `image[]` for several) or JSON with
  base64 pictures. Models that edit by instruction (Qwen-Image 2.1, FLUX.1 Kontext)
  follow it, combining up to several pictures; others repaint the picture guided by
  the prompt, changing it by `strength` (0 to 1, default 0.6).
- **Extras** OpenAI's API doesn't have: `negative_prompt`, `steps`, `cfg_scale`,
  `seed`. Without them, the model's own defaults apply, as on the Image tab.
- One picture at a time: other requests wait their turn. Every picture is also saved
  in the `images` folder, so it shows on the page's Image tab.
- With `page = local` or `network`, the page's Image tab starts on the same model,
  and it and the API share one image engine.
- A chat model and an image model share the GPU. The image engine keeps weights in
  system RAM when the GPU is full, and frees them after 10 idle minutes; still, on a
  10 GB card pair a small chat model with it, serve one at a time, or set
  `unload_chat` (below).

### Giving pictures and videos the whole GPU

With `unload_chat = yes` under `[image]` in `opstudio.ini`, opStudio unloads the chat
model while a picture or video is being made and loads it again afterwards, with the
same settings. It works in headless mode (the images API and the page) and in the
normal opStudio. The default is `no`.

- A chat reply being written finishes first (opStudio waits up to 5 minutes, then
  reports that the chat model is busy).
- Until the chat model is back, the Chat tab says it's unloaded and programs calling
  the chat API can't connect: have them retry.
- The image engine is stopped afterwards to free the GPU, so every picture loads the
  image model afresh. Pictures that are waiting their turn, or asked for together
  (`n` in the API), share one unload and reload.
- **Unload** on the Chat tab while it's away keeps it unloaded.

### Loading a model at start

Once `opstudio.ini` names a model, the normal opStudio (`opStudio.bat`,
`start.bat`) loads it when it starts, too, so it's ready on the Chat tab:

- The page opens at once and the model loads in the background. The Chat tab shows
  **⏳ Loading … from `opstudio.ini`**, then the model, with *Loaded when opStudio
  started, from `opstudio.ini`*. You can still load a different one by hand.
- It only loads a model that's already downloaded. If `model` is a repo that isn't
  here yet, the Chat tab says so: download it on Discover (or start `headless.bat`
  once, which downloads it).
- If something's wrong in `opstudio.ini`, or the model can't load, the Chat tab says
  why, and opStudio works as usual.
- It uses `context`, `gpu_layers`, `vision` and `api_port` from the file. The `[ui]`
  section is for headless mode only.
- Don't want it? Set `load_at_start = no` under `[model]`, or leave `model =`
  empty. Without an `opstudio.ini`, opStudio starts with no model loaded, as before.

### Using the page from another computer

To use opStudio from a laptop or another PC on the same network, while the model
runs on this one:

1. **Set a login.** In `opstudio.ini`, under `[ui]`:

   ```ini
   [ui]
   page = network        # off = no page · local = this computer only · network = other computers too
   port = 7860
   username = opstudio
   password = pick-a-password-of-8-or-more
   ```

   `page = network` needs a password of at least 8 characters, or headless mode
   won't start. The password is stored in `opstudio.ini` as plain text, so use one
   you don't use anywhere else.
2. **Start `headless.bat`.** Besides the API address, it prints the page's
   addresses and its certificate's fingerprint, e.g.:

   ```
      The opStudio page: https://127.0.0.1:7860  (this computer)
                         https://192.168.1.23:7860  (other computers on this network)
      HTTPS with opStudio's own certificate. Each browser warns the first time (“not private”): …
      Its fingerprint (SHA-256), to check what the browser shows: 2D:89:2A:…
      Sign in as “opstudio” with the password from opstudio.ini.
   ```

   The first time, Windows may ask whether to let Python through the firewall:
   allow it on **private** networks.
3. **On the other computer, open that address** (the `https://192.168…` one) in a
   browser. The first time, the browser warns that the connection isn't private
   (see [HTTPS](#https) below): choose **Advanced → Proceed** (Chrome, Edge) or
   **Show Details → visit this website** (Safari, iPhone). Then sign in. The model
   from `opstudio.ini` is already loaded on the Chat tab; everything else works as
   usual (Discover, Image, loading another model).
4. **Stop it** with Ctrl+C in the headless window, **⏻ Quit** on the page, or
   `stop-opStudio.bat`.

**Phones and lost connections:** a phone cuts the page's connection when you switch
apps or the screen locks. opStudio keeps working: replies, pictures, videos and
downloads finish on the PC and are saved. When you come back, the page reloads itself
if it has to and shows the same chat and tab, your unsent text, and the finished (or
still running) reply, picture or video. Other settings on the page, such as the chosen
image model, go back to their defaults. **Stop** ends a reply and keeps what was
written so far. Closing the tab forgets which chat was open: it's under **Saved chats**.

Safety:
- Anyone who signs in can do everything opStudio can: chat, download and load
  models, make pictures, read saved chats, and stop it. Share the login only with
  people you'd let use this computer that way.
- Use it on a network you trust (home or office). Don't forward the port on your
  router to reach it from the internet; use a VPN for that.
- The API (`:8081`) stays on this computer only, even with `page = network`.
- `page = local` serves the page on this computer only (no login needed, though you
  can set one).

### HTTPS

With `page = network` the page uses **HTTPS** by default, so the page, your
password and your chats are encrypted on the network.

- **opStudio's own certificate (the default).** opStudio makes it the first time,
  for this computer's names and network addresses, and keeps it in the `certs`
  folder (renewed when the computer's address changes or after about a year).
  Because no certificate authority vouches for it, each browser warns once that the
  connection "isn't private"; continue past the warning as in step 3. To be sure
  you're talking to your opStudio, compare the **fingerprint** the headless window
  prints with the one the browser shows (click the warning or padlock → certificate
  → SHA-256 fingerprint).
- **Your own certificate (no warnings).** Make one the browsers trust and set both
  files under `[ui]`:

  ```ini
  cert_file = C:\certs\opstudio.pem
  key_file = C:\certs\opstudio-key.pem
  ```

  Two easy ways: **mkcert** (`mkcert -install`, then
  `mkcert 192.168.1.23 mypc.local localhost`; install its root certificate on each
  phone or laptop too), or **Tailscale**, whose `tailscale cert` gives a certificate
  browsers already trust, for its `….ts.net` address.
- **Turning it off:** `https = no` serves plain `http` (the page and password then
  travel unencrypted). `https = yes` uses HTTPS for `page = local` too.
- **The normal opStudio** uses HTTPS the same way when started with
  `start.bat --host 0.0.0.0` (it then has no login, so prefer headless mode with
  `page = network`); `--https no` turns it off.
- HTTPS needs the `cryptography` package, added to `requirements.txt` for this. If
  opStudio says it's missing after an update, run `setup.bat` again.
- The page on this computer only (`page = local`, the normal opStudio) stays plain
  `http`: browsers already treat `127.0.0.1` as secure, and it never leaves the
  computer. The API stays plain `http` on this computer only.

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
6. **Find your pictures.** The finished picture appears large, and first in the
   **Your pictures** strip below, which shows every saved picture, newest first.
   Click one there to show it large again. Every picture is saved as a PNG in
   `images\`, named with the time and seed, e.g. `20261213-142501-seed123456.png`.
7. **Delete one you don't want.** Show it large (click it in the strip), press
   **🗑 Delete this picture** and **OK**. It's deleted from `images\` for good, not
   moved to the Recycle Bin, and the next newest picture shows.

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

There are two ways to change a picture:

- **Edit it as instructed:** say what to change and the rest stays as it was, e.g.
  *make the sky stormy*, *remove the cup on the table*, *change the sign to say
  OPEN*, *turn it into a pencil sketch*. Works with Qwen-Image 2.1 (Turbo too) and
  FLUX.1 Kontext.
- **Rework it:** repaint the whole picture in the prompt's direction, e.g. *as a
  watercolor*, *at night*. Works with every family.

#### Edit your first picture (step by step)

The example uses Qwen-Image 2.1 Turbo, set up as in
[Your first picture](#your-first-picture-step-by-step).

1. **Get the editing part (once).**
   - On the **Image** tab, pick the model in **Image model**.
   - The line below it should say **✏️ Can also edit a picture by instruction.**
   - Qwen-Image 2.1 needs one extra part to look at the picture it edits: the
     **Qwen3-VL vision projector** (1.2 GB). Models downloaded since editing was
     added include it. If yours was downloaded earlier, the line lists it under
     **To edit by instruction it also needs**: press **⬇ Download missing parts**
     and wait for the bar to finish.
2. **Add the picture.** Any of these work:
   - drag a picture file onto **Start from a picture**, or click the box to choose
     one;
   - copy a picture and paste it into the box;
   - press **✏️ Edit or rework this picture** under one you just made.

   **Width** and **Height** (under *More settings*) change to the picture's shape,
   about 1 megapixel.
3. **Leave Edit it as instructed chosen.** It's the default when the model can edit,
   and the prompt box becomes **What to change**.
4. **Say what to change.** One change at a time works best, said plainly, e.g.
   *make the sky stormy* or *replace the dog with a cat*. To change text in the
   picture, quote it: *change the sign to say "OPEN"*.
5. **Press 🎨 Generate.** The status shows "editing your picture" and the live
   preview. The first edit takes longer, because the engine also loads the vision
   projector.
6. **Keep going or start over.**
   - The result goes to the **Your pictures** strip and `images\` like any other
     picture.
   - To change it further, press **✏️** under it: it moves into **Start from a
     picture** with Edit still chosen.
   - Didn't come out right? Press **🎨 Generate** again for a different try (with
     **Seed** at −1), or reword the instruction.
   - Remove the picture (**✕** on the box) to go back to painting from a prompt.

#### Combine two pictures

With **Edit it as instructed** chosen, a second box appears: **Picture 2**. Put a
second picture there (upload, paste, or drag) and say how to combine them, calling
them *picture 1* (the top box) and *picture 2*:

- *put the person from picture 1 into the scene in picture 2*
- *dress the man in picture 1 in the jacket from picture 2*
- *put the logo from picture 2 on the mug in picture 1*

The status shows "combining your 2 pictures". The result has the shape of picture
1, so put the one whose framing you want to keep there. Qwen-Image 2.1 (Turbo too)
is the best at this; FLUX.1 Kontext accepts two but often follows mostly the first.
A second picture makes each try slower and needs more GPU memory. Picture 2 is
used only for editing: **Rework it** ignores it.

#### Rework a picture

Follow steps 2–6, but choose **Rework it** in step 3 and describe the picture you
want in **Prompt**. **Strength** sets how much changes:

| Strength | What you get |
|---|---|
| about 0.3 | close to the picture: lighter changes of color and style |
| 0.6 (default) | new style and details, same composition |
| about 0.9 | little more than the layout is kept |

Rework works with every family, so it's also the way to change a picture with
Z-Image Turbo or FLUX.1 schnell/dev, which can't edit by instruction.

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
unload it on the Chat tab first, or set `unload_chat = yes` in `opstudio.ini`. Other
families, and other editing models such as
Qwen-Image-Edit (Qwen-Image 2.1 edits by itself), show as "can't run yet"; the list
is `KITS` in `opstudio/imagekits.py`, which names the sd-server recipe for each
family.

## Generating video

The **Video** tab makes short clips (a few seconds) from a prompt, or animates a
picture you give it. It runs on the image engine (stable-diffusion.cpp's
`sd-server`), so there's nothing extra to install: set up image generation on the
Image tab once, and video works too.

1. Open the **Video** tab and pick a model. The first time, press **⬇ Download**
   next to it (it fetches the model and the parts it needs; parts shared between
   models are downloaded once).
2. Optionally add a start picture (it becomes the first frame).
3. Type a prompt that describes the motion, e.g. *a red fox trots through fresh
   snow, slow camera pan, soft morning light*, and press **🎬 Generate**.

A preview frame shows while it works; the finished clip plays in the page and is
saved in `videos\`. Expect minutes per clip on an RTX 3080: the defaults
(832×480, 2–3 seconds) are a good start. More frames or a bigger size take much
longer. Unload any chat model first so the video gets the whole GPU.

To watch an earlier clip, pick it in **Saved videos** under the player (newest
first). To delete the one that's showing, press **🗑 Delete this video** and **OK**:
it's deleted from `videos\` for good, not moved to the Recycle Bin.

| Model | Download (all parts) | Start picture | Notes |
|---|---|---|---|
| Wan 2.2 TI2V 5B | about 9 GB | optional | The all-rounder: text or picture to video, 24 fps |
| Wan 2.1 T2V 1.3B | about 7 GB | — | Smallest and fastest; text to video only |
| Wan 2.1 I2V 14B 480p | about 14 GB | required | Best motion when animating a picture; slow, much of it runs from system RAM (32 GB+ recommended) |

**Downloading from the Discover tab works too.** Search e.g. `Wan2.2-TI2V-5B`: the
three models above show as **Video generation** with 🎬, from any uploader and in
any quantization. Download one there and it goes where the Video tab looks, with
the parts it needs; other Wan models show as video models opStudio can't run yet.
Earlier versions of opStudio saved Wan files from Discover among the chat models
(`models\`), where the Video tab couldn't see them. opStudio now moves them to
`image-models\` when it starts or when you open the Video tab, and says so.

All three share the umt5-xxl text encoder (4.2 GB). **More settings** has the
frame count (Wan makes 4n+1 frames, e.g. 33 or 49; length = frames ÷ fps), FPS,
steps, CFG, flow shift and seed. Video models live in
`image-models\diffusion_models\video__<model>\`; the list is `KITS` in
`opstudio/videokits.py`, which names the sd-server recipe for each.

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
