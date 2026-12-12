# opStudio

A small, LM Studio–style app for running open-weight language models locally,
written in Python. Built for a Windows 11 PC with an NVIDIA GPU (developed with
an RTX 3080 in mind), and it also runs on macOS/Linux.

- **Discover:** search Hugging Face for GGUF models, see every quantization with
  its size and a 🟢/🟡/🔴 "fits in your VRAM" estimate, download with progress.
- **Chat:** load a model onto the GPU, chat with streaming replies,
  tokens/second stats, collapsible "thinking" for reasoning models, a system
  prompt, and sampling settings.
- **Images:** with a vision model (Gemma 3, Qwen-VL, Mistral Small…) downloaded
  together with its `mmproj` vision projector, attach or paste images in the
  message box and ask about them. Models that can see are marked 🖼.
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
something like `qwen3 8b`, click a repository row, click a file row (the
**Q4_K_M** file is chosen for you), download it, then **Load** it
on the **Chat** tab.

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
| `opstudio/app.py` | Gradio UI: Chat and Discover tabs |
| `opstudio/engine.py` | Starts/stops `llama-server` and streams replies from it; optional in-process `llama-cpp-python` backend |
| `opstudio/catalog.py` | Hugging Face search, quantization listing, downloads, local model library |
| `opstudio/hardware.py` | GPU detection via `nvidia-smi` and the VRAM-fit estimate |
| `opstudio/chats.py` | Saving and loading conversations |
| `opstudio/fetch_llama.py` | Downloads the official llama.cpp Windows build |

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
start.bat --host 0.0.0.0       expose the UI on your network (no login — be careful)
start.bat --backend python     use llama-cpp-python in-process
start.bat --no-browser
```

Environment variables:
- `OPSTUDIO_MODELS`: store models somewhere else (e.g. a bigger drive).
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
  Embeddings, Speech. opStudio runs Text and Vision; other types are labelled
  "can't run this type yet".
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

## Troubleshooting

- **Load failed:** the message shows the end of `logs\llama-server.log`, which has
  the full llama.cpp output.
- **"No inference engine found":** run `setup.bat` (or `setup.bat --force`).
- **Port in use:** another opStudio or LM Studio server is running; use `--api-port`.
