"""Download the latest official stable-diffusion.cpp build into bin/sd.cpp/.

    python -m opstudio.fetch_sd            # best build for this computer
    python -m opstudio.fetch_sd --force    # replace an existing install
    python -m opstudio.fetch_sd --cpu      # CPU-only build

opStudio's Image tab calls install() itself the first time you set it up.
Builds: Windows CUDA 12 (NVIDIA), Vulkan (other GPUs) or CPU; Linux Vulkan
(NVIDIA/AMD) or CPU; macOS Apple Silicon (Metal).
"""
import argparse
import json
import os
import platform
import re
import shutil
import stat
import sys
import urllib.request
import zipfile
from pathlib import Path

from . import hardware, paths

API = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases?per_page=10"
RELEASES = "https://github.com/leejet/stable-diffusion.cpp/releases"
HEADERS = {"User-Agent": "opstudio-setup", "Accept": "application/vnd.github+json"}
TARGET = paths.BIN / "sd.cpp"
EXE = "sd-server.exe" if os.name == "nt" else "sd-server"

# e.g. sd-master-786ac39-bin-win-cuda12-x64.zip, cudart-sd-bin-win-cu12-x64.zip
WIN_CUDA_RE = re.compile(r"^sd-.*-bin-win-cuda(\d+)-x64\.zip$", re.IGNORECASE)
WIN_CUDART_RE = re.compile(r"^cudart-sd-bin-win-cu(\d+)-x64\.zip$", re.IGNORECASE)
WIN_VULKAN_RE = re.compile(r"^sd-.*-bin-win-vulkan-x64\.zip$", re.IGNORECASE)
WIN_CPU_RE = re.compile(r"^sd-.*-bin-win-cpu-x64\.zip$", re.IGNORECASE)
LINUX_VULKAN_RE = re.compile(r"^sd-.*-bin-Linux-.*-x86_64-vulkan\.zip$", re.IGNORECASE)
LINUX_CPU_RE = re.compile(r"^sd-.*-bin-Linux-[^-]+-[\d.]+-x86_64\.zip$", re.IGNORECASE)
MAC_RE = re.compile(r"^sd-.*-bin-Darwin-.*-arm64\.zip$", re.IGNORECASE)


def find_sd_server():
    """The installed sd-server executable, or one on PATH, or None."""
    if TARGET.exists():
        hits = sorted(TARGET.rglob(EXE))
        if hits:
            return hits[0]
    found = shutil.which("sd-server")
    return Path(found) if found else None


def installed_version():
    try:
        return (TARGET / "VERSION").read_text().strip()
    except OSError:
        return None


def pick_assets(assets, system, machine, nvidia, cpu_only=False):
    """(main build, CUDA runtime or None) for this computer, or (None, None)."""
    def first(rx):
        return next((a for a in assets if rx.search(a["name"])), None)
    system, machine = system.lower(), machine.lower()
    if system == "windows":
        if nvidia and not cpu_only:
            cuda = sorted((a for a in assets if WIN_CUDA_RE.search(a["name"])),
                          key=lambda a: int(WIN_CUDA_RE.search(a["name"]).group(1)))
            if cuda:
                major = WIN_CUDA_RE.search(cuda[-1]["name"]).group(1)
                runtime = next((a for a in assets if (m := WIN_CUDART_RE.search(a["name"]))
                                and m.group(1) == major), None)
                return cuda[-1], runtime
        main = (None if cpu_only else first(WIN_VULKAN_RE)) or first(WIN_CPU_RE)
        return main, None
    if system == "linux" and machine in ("x86_64", "amd64"):
        main = (None if cpu_only else first(LINUX_VULKAN_RE) if nvidia else None) \
            or first(LINUX_CPU_RE)
        return main, None
    if system == "darwin" and machine == "arm64":
        return first(MAC_RE), None
    return None, None


def _download(url, dest, label, progress):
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
            if progress:
                progress(done, total, label)


def _extract(zpath, target):
    """Unzip, refusing entries that would land outside the target folder."""
    target = target.resolve()
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            dest = (target / m.filename).resolve()
            if dest != target and target not in dest.parents:
                raise RuntimeError(f"Unsafe path in {zpath.name}: {m.filename}")
        z.extractall(target)


def _has_cuda_runtime(folder):
    return any(folder.rglob("cudart64_*.dll")) and any(folder.rglob("cublas64_*.dll"))


def latest_choice(cpu_only=False):
    """(release tag, main asset, runtime asset or None) for this computer."""
    req = urllib.request.Request(API, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        releases = json.load(r)
    nvidia = hardware.detect_gpu() is not None
    for rel in sorted(releases, key=lambda x: x.get("published_at") or "", reverse=True):
        main, runtime = pick_assets(rel.get("assets", []), platform.system(),
                                    platform.machine(), nvidia, cpu_only)
        if main:
            return rel.get("tag_name", ""), main, runtime
    raise RuntimeError("No stable-diffusion.cpp build for this computer in recent "
                       f"releases. Download one from {RELEASES} and unzip it into {TARGET}")


def install(progress=None, cpu_only=False):
    """Download and unpack sd.cpp; returns the sd-server path.

    progress(done_bytes, total_bytes, label) is called while downloading.
    The CUDA runtime is fetched only if the build doesn't already include it.
    """
    tag, main, runtime = latest_choice(cpu_only)
    tmp = paths.BIN / "sd.cpp.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        todo = [main]
        for i, a in enumerate(todo):
            zpath = paths.BIN / a["name"]
            _download(a["browser_download_url"], zpath, a["name"], progress)
            _extract(zpath, tmp)
            zpath.unlink()
            if i == 0 and runtime and not _has_cuda_runtime(tmp):
                todo.append(runtime)
        if TARGET.exists():
            shutil.rmtree(TARGET)
        tmp.rename(TARGET)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    (TARGET / "VERSION").write_text(tag + "\n")
    exe = find_sd_server()
    if exe is None:
        raise RuntimeError(f"The download didn't contain {EXE}. Try again, or get it from "
                           f"{RELEASES}.")
    if os.name != "nt":
        for p in exe.parent.iterdir():
            if p.is_file() and not p.suffix:
                p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return exe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="replace an existing install")
    ap.add_argument("--cpu", action="store_true", help="CPU-only build")
    args = ap.parse_args()
    if find_sd_server() and installed_version() and not args.force:
        print(f"stable-diffusion.cpp already installed ({installed_version()}). "
              "Use --force to update.")
        return 0

    def show(done, total, label):
        print(f"\r  {label}: {done / 1e6:6.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    exe = install(show, cpu_only=args.cpu)
    print(f"\nInstalled stable-diffusion.cpp {installed_version()} ({exe})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
