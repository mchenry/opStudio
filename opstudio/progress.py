"""Download progress opStudio tracks itself, shown as a text bar in the page.

Why not Gradio's own progress bar: Hugging Face turns its download bars off when it
isn't writing to a terminal (always the case for windowless opStudio), so there's
nothing for Gradio to follow. Instead each download gets a Progress: Hugging Face
reports bytes to it through `tqdm_class`, the download runs in a thread, and the page
handler shows `text()` every second.
"""
import os
import threading
import time
from pathlib import Path

BAR_CELLS = 24
_NULL = open(os.devnull, "w", encoding="utf-8")   # where the bars' own drawing goes


GIB, MIB = 1024 ** 3, 1024 ** 2      # "GB" as shown everywhere else in opStudio


def _gb(n):
    return f"{n / GIB:.1f} GB" if n >= 0.1 * GIB else f"{n / MIB:.0f} MB"


def _duration(s):
    if s < 60:
        return "under a minute"
    if s < 3600:
        return f"about {round(s / 60)} min"
    return f"about {s / 3600:.1f} h"


class Progress:
    def __init__(self, total=0, files=1):
        self.lock = threading.Lock()
        self.total = int(total)       # bytes expected overall (an estimate is fine)
        self.files = files            # how many files this download has
        self.file_no = 0
        self.label = ""
        self.base = 0                 # bytes of files already finished
        self.bars = []                # live byte counters of the current file
        self.direct = None            # (done, total) when the work reports bytes itself
        self.samples = []             # (time, bytes) for the speed

    # --- fed by the download ---

    def start_file(self, label):
        with self.lock:
            self.file_no += 1
            self.label = label
            self.bars = []

    def finish_file(self, size):
        with self.lock:
            self.base += int(size)
            self.bars = []

    def set(self, done, total, label=""):
        """For work that reports (bytes done, bytes total) itself, e.g. the engine setup."""
        with self.lock:
            self.direct = (int(done), int(total or 0))
            if label:
                self.label = label

    def tqdm_class(self):
        """A tqdm class for hf_hub_download(tqdm_class=...) that feeds this Progress.

        A plain tqdm (not Hugging Face's own subclass), so it's never switched off; it
        draws into os.devnull. Xet downloads report on two bars: bytes written (counted)
        and network bytes, which can differ through compression (skipped)."""
        from tqdm.std import tqdm as base
        prog = self

        class Bar(base):
            def __init__(self, *args, **kwargs):
                kwargs.pop("name", None)
                kwargs["file"], kwargs["disable"] = _NULL, False
                super().__init__(*args, **kwargs)
                if "downloading bytes" not in str(kwargs.get("desc") or ""):
                    with prog.lock:
                        prog.bars.append(self)

        return Bar

    # --- read by the page ---

    def done(self):
        with self.lock:
            if self.direct:
                return self.direct[0]
            return self.base + sum(int(getattr(b, "n", 0) or 0) for b in self.bars)

    def _total(self, done):
        with self.lock:
            total = self.direct[1] if self.direct else self.total
        return max(total, done)

    def _speed(self, done):
        now = time.time()
        self.samples.append((now, done))
        self.samples = [s for s in self.samples if now - s[0] <= 8] or [(now, done)]
        t0, b0 = self.samples[0]
        return (done - b0) / (now - t0) if now - t0 >= 1 else None

    def text(self, title="Downloading"):
        done = self.done()
        total = self._total(done)
        frac = min(done / total, 1.0) if total else 0.0
        filled = int(frac * BAR_CELLS)
        bar = "█" * filled + "░" * (BAR_CELLS - filled)
        line = f"`{bar}` **{frac * 100:.0f}%** · {_gb(done)}"
        if total:
            line += f" of {_gb(total)}"
        speed = self._speed(done)
        if speed:
            line += f" · {speed / MIB:.0f} MB/s"
            if total and done < total:
                line += f" · {_duration((total - done) / speed)} left"
        which = ""
        if self.label:
            which = f" `{self.label}`"
            if self.files > 1 and self.file_no:
                which += f" (file {self.file_no} of {self.files})"
        return f"⬇ **{title}**{which}…\n\n{line}"

    def percent(self):
        done = self.done()
        total = self._total(done)
        return round(min(done / total, 1.0) * 100) if total else 0


def fetch(hf_hub_download, repo_id, filename, local_dir, prog=None):
    """hf_hub_download with this Progress counting the bytes. Returns the local path."""
    if prog is None:
        return hf_hub_download(repo_id, filename, local_dir=local_dir)
    prog.start_file(Path(filename).name)
    try:
        path = hf_hub_download(repo_id, filename, local_dir=local_dir,
                               tqdm_class=prog.tqdm_class())
    except TypeError as e:            # an older huggingface_hub without tqdm_class
        if "tqdm_class" not in str(e):
            raise
        path = hf_hub_download(repo_id, filename, local_dir=local_dir)
    try:
        size = Path(path).stat().st_size
    except (OSError, TypeError):
        size = 0
    prog.finish_file(size)
    return path


def watch(work, prog, title="Downloading", every=1.0):
    """Run work() in a thread. Yields prog.text() every `every` seconds while it runs;
    returns work()'s result, or raises its error."""
    out = {}

    def run():
        try:
            out["value"] = work()
        except BaseException as e:      # handed to the page handler below
            out["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    while True:
        t.join(every)
        if not t.is_alive():
            break
        yield prog.text(title)
    if "error" in out:
        raise out["error"]
    return out.get("value")
