"""[image] unload_chat = yes: pictures and videos get the whole GPU.

While one is being made the chat model is unloaded; afterwards sd-server is stopped
(it would otherwise keep GPU memory for a while) and the chat model is loaded again
with the same settings, in the background. Work that overlaps or is waiting its turn
shares one unload: the chat model comes back after the last of it.
"""
import threading
import time
from contextlib import contextmanager

CHAT_WAIT_S = 300       # how long to let a chat reply finish before giving up
TRIES = 3               # GPU memory can take a moment to come free


class GpuSwap:
    def __init__(self, engine, images):
        self.engine = engine            # engine.Engine
        self.images = images            # imagegen.ImageEngine
        self.users = 0                  # pictures/videos being made or waiting
        self.closed = False
        self._state = threading.Lock()  # guards users and _thread
        self._gate = threading.Lock()   # one at a time makes room
        self._thread = None             # gives the GPU back to the chat model

    @contextmanager
    def turn(self):
        """Hold the GPU for a picture or video. Raises RuntimeError if the chat model
        stays busy. Turns may overlap and nest."""
        with self._state:
            self.users += 1
        try:
            with self._gate:
                self._make_room()
            yield
        finally:
            with self._state:
                self.users -= 1
                if not self.users and not self.closed and self.engine.aside:
                    self._thread = threading.Thread(target=self._give_back, daemon=True,
                                                    name="chat-reload")
                    self._thread.start()

    def close(self):
        """opStudio is stopping: don't bring the chat model back."""
        self.closed = True
        self._abort_reload()

    def _abort_reload(self):
        while self._thread is not None and self._thread.is_alive():
            self.engine.abort_load()
            self._thread.join(0.5)

    def _make_room(self):
        self._abort_reload()            # it was just coming back: no point finishing
        deadline = time.time() + CHAT_WAIT_S
        while self.engine.busy():       # let the reply being written finish
            if time.time() > deadline:
                raise RuntimeError("The chat model is still answering, so it wasn't "
                                   "unloaded to make room. Try again when it's done.")
            time.sleep(0.5)
        name = self.engine.set_aside()
        if name:
            print(f"⏸ {name} unloaded to make room on the GPU", flush=True)

    def _give_back(self):
        self.images.stop()
        for attempt in range(1, TRIES + 1):
            if self.users or self.closed:
                return
            try:
                name = self.engine.bring_back()
                if name:
                    print(f"▶ {name} loaded again", flush=True)
                return
            except Exception as e:
                if self.users or self.closed:       # stopped on purpose
                    return
                if attempt == TRIES:
                    print(f"❌ The chat model couldn't be loaded again: {e}", flush=True)
                else:
                    time.sleep(2)
