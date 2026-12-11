# opStudio

A small, LM Studio–style app for running open-weight language models locally,
written in Python. Built for a Windows 11 PC with an NVIDIA GPU (developed with
an RTX 3080 in mind), and it also runs on macOS/Linux.

- **Discover:** search Hugging Face for GGUF models, see every quantization with
  its size and a 🟢/🟡/🔴 "fits in your VRAM" estimate, download with progress.
- **Chat:** load a model onto the GPU, chat with streaming replies,
  tokens/second stats, collapsible "thinking" for reasoning models, a system
  prompt, and sampling settings.
- **History:** every conversation is saved as JSON in `chats/` and can be reopened.
- **Local API:** while a model is loaded, an OpenAI-compatible endpoint runs at
  `http://127.0.0.1:8081/v1`, so other scripts and tools can use the same model.

## Setup (Windows)

Prerequisites: Python 3.10–3.12 from python.org (tick "Add python.exe to PATH")
and a current NVIDIA driver.

**Quickest:** double-click `opStudio.bat`. The first time it runs setup, then it
starts opStudio; after that it just starts it.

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
something like `qwen3 8b`, pick a **Q4_K_M** file, download it, then **Load** it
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

## Troubleshooting

- **Load failed:** the message shows the end of `logs\llama-server.log`, which has
  the full llama.cpp output.
- **"No inference engine found":** run `setup.bat` (or `setup.bat --force`).
- **Port in use:** another opStudio or LM Studio server is running; use `--api-port`.
