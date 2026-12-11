"""Download the latest official llama.cpp Windows build into bin/llama.cpp/.

    python -m opstudio.fetch_llama            # CUDA 12 build (NVIDIA GPUs)
    python -m opstudio.fetch_llama --force    # replace an existing install
    python -m opstudio.fetch_llama --cpu      # CPU-only build

On macOS/Linux it prints install instructions instead.
"""
import argparse
import json
import os
import re
import shutil
import sys
import urllib.request
import zipfile

from . import paths

# Not /releases/latest: llama.cpp marks its regular bXXXX builds as pre-releases,
# so "latest" can point at a release with no Windows binaries. Scan recent ones.
API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20"
RELEASES = "https://github.com/ggml-org/llama.cpp/releases"
HEADERS = {"User-Agent": "opstudio-setup", "Accept": "application/vnd.github+json"}
# Matches e.g. llama-b6xxx-bin-win-cuda-12.4-x64.zip, cudart-llama-bin-win-cu12.4-x64.zip
CUDA_RE = re.compile(r"-bin-win-(?:cuda-)?(?:cu)?(\d+)\.(\d+)-x64\.zip$", re.IGNORECASE)
CPU_RE = re.compile(r"-bin-win-(?:cpu|avx2)-x64\.zip$", re.IGNORECASE)
TARGET = paths.BIN / "llama.cpp"


def pick_cuda(assets, major):
    main, cudart = [], []
    for a in assets:
        m = CUDA_RE.search(a["name"])
        if not m or int(m.group(1)) != major:
            continue
        ver = (int(m.group(1)), int(m.group(2)))
        (cudart if a["name"].lower().startswith("cudart") else main).append((ver, a))
    if not main:
        return []
    main.sort(key=lambda x: x[0])
    best_ver, best = main[-1]
    same = [a for v, a in cudart if v == best_ver] or [a for _, a in sorted(cudart, key=lambda x: x[0])]
    return [best] + ([same[-1]] if same else [])


def pick_cpu(assets):
    hits = [a for a in assets if CPU_RE.search(a["name"]) and not a["name"].lower().startswith("cudart")]
    return hits[:1]


def download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="replace an existing install")
    ap.add_argument("--cpu", action="store_true", help="CPU-only build")
    ap.add_argument("--cuda-major", type=int, default=12,
                    help="CUDA major version of the build (12 works with any recent driver)")
    args = ap.parse_args()

    if os.name != "nt":
        print("Automatic download is for Windows. Install llama.cpp yourself:\n"
              "  macOS:  brew install llama.cpp\n"
              "  Linux:  see https://github.com/ggml-org/llama.cpp (build with -DGGML_CUDA=ON)\n"
              "opStudio finds `llama-server` on your PATH.")
        return 0

    version_file = TARGET / "VERSION"
    if TARGET.exists() and not args.force:
        tag = version_file.read_text().strip() if version_file.exists() else "unknown version"
        print(f"llama.cpp already installed ({tag}). Use --force to update.")
        return 0

    print("Looking up the latest llama.cpp build…")
    req = urllib.request.Request(API, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        releases = json.load(r)
    release, chosen = None, []
    for rel in sorted(releases, key=lambda x: x.get("published_at") or "", reverse=True):
        assets = rel.get("assets", [])
        chosen = pick_cpu(assets) if args.cpu else pick_cuda(assets, args.cuda_major)
        if chosen:
            release = rel
            break
    if not chosen:
        print("Couldn't find a matching Windows build in recent releases.\n"
              f"Download one manually from {RELEASES} and unzip it into {TARGET}")
        return 1

    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)
    for a in chosen:
        print(f"Downloading {a['name']}")
        zpath = paths.BIN / a["name"]
        download(a["browser_download_url"], zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(TARGET)
        zpath.unlink()
    version_file.write_text(release.get("tag_name", "") + "\n")
    print(f"Installed llama.cpp {release.get('tag_name')} to {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
