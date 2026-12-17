"""The notification-area (system tray) icon of headless mode in the background
(headless-background.bat): its state on hover, a right-click menu, and Quit.

Windows only, and optional: without pystray (setup.bat installs it) start() returns
False and the launcher uses pop-ups instead. A Tray that isn't started does nothing,
so headless mode can use one without checking.
"""
import os
import subprocess
import threading
import time
import webbrowser

from . import paths
from .hardware import no_window

# Windows' limits for the texts, less their end marker; pystray fails on longer ones.
TIP_MAX, NOTE_MAX, NOTE_TITLE_MAX = 127, 255, 63
READY, WORKING, PROBLEM = "#22c55e", "#f59e0b", "#ef4444"     # the dot's color

_shown = None           # the started Tray, for hide()


def hide():
    """Take the icon away now. Needed before os._exit: Windows would keep showing it
    until the mouse passes over it."""
    if _shown is not None:
        _shown._hide()


def _cut(text, limit):
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _picture(dot):
    """The icon: a white ring (the o of opStudio) on indigo, with a state dot."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, 63, 63), 14, fill="#4f46e5")
    d.ellipse((12, 12, 48, 48), outline="white", width=8)
    d.ellipse((36, 36, 63, 63), fill=dot, outline="#1e1b4b", width=3)
    return img


class Tray:
    def __init__(self):
        self.icon = None
        self.engine = None      # engine.Engine and imagegen.ImageEngine, once they exist
        self.images = None
        self.links = {}         # what the menu offers: page, network, chat, pictures
        self._dot = None
        self._problem_told = False
        self._over = False

    # ---------- for the launcher and headless mode ----------

    def start(self):
        """Show the icon. False if it can't be shown."""
        global _shown
        if os.name != "nt":
            return False
        up = threading.Event()
        problem = []

        def show(icon):
            try:
                icon.visible = True
                self.icon = icon
            except Exception as e:
                problem.append(e)
            up.set()

        def loop():
            try:
                import pystray
                icon = pystray.Icon("opStudio", _picture(WORKING), "opStudio: starting…",
                                    self._menu(pystray))
                icon.run(show)
            except Exception as e:
                problem.append(e)
                up.set()
        # our own daemon thread: pystray's run_detached would keep the process alive
        threading.Thread(target=loop, daemon=True, name="tray").start()
        up.wait(10)
        if self.icon is None:
            why = problem[0] if problem else "Windows didn't answer"
            print(f"No tray icon: {why}. (It needs pystray: run setup.bat again.)",
                  flush=True)
            return False
        self._dot = WORKING
        _shown = self
        return True

    def status(self, text, dot=WORKING):
        """The text shown on hover, and the dot's color."""
        icon = self.icon
        if icon is None:
            return
        try:
            icon.title = _cut(f"opStudio: {text}", TIP_MAX)
            if dot != self._dot:
                icon.icon = _picture(dot)
                self._dot = dot
        except Exception as e:
            print(f"Tray icon: {e}", flush=True)

    def failed(self, text):
        """opStudio is about to stop, once the pop-up about it is closed."""
        self._over = True
        self.status(text, PROBLEM)

    def notify(self, text):
        """A Windows notification."""
        if self.icon is None:
            return
        try:
            self.icon.notify(_cut(text, NOTE_MAX), _cut("opStudio headless", NOTE_TITLE_MAX))
        except Exception as e:
            print(f"Tray icon: {e}", flush=True)

    def ready(self, **links):
        """Everything is loaded: offer the addresses, and follow what's going on."""
        if self.icon is None:
            return
        self.links = {k: v for k, v in links.items() if v}
        try:
            import pystray
            self.icon.menu = self._menu(pystray)
        except Exception as e:
            print(f"Tray icon: {e}", flush=True)
        threading.Thread(target=self._follow, daemon=True, name="tray-status").start()

    # ---------- the state ----------

    def _state(self):
        """(text, dot) for what opStudio is doing now."""
        engine, images = self.engine, self.images
        chat = engine.model_name if engine is not None else None
        aside = engine.aside_name if engine is not None else None
        swap = images.swap if images is not None else None
        if aside and engine.aside_problem and not (swap and swap.users):
            return f"couldn't load {aside} again (see the log)", PROBLEM
        if aside and swap and swap.users:
            return "making a picture or video (chat is unloaded meanwhile)", WORKING
        if aside:
            return f"loading {aside} again", WORKING
        if images is not None and images.job_id:
            return "making a picture or video", WORKING
        return f"ready · {chat}" if chat else "ready", READY

    def _follow(self):
        while self.icon is not None and not self._over:
            text, dot = self._state()
            if self._over:
                return
            self.status(text, dot)
            if dot == PROBLEM and not self._problem_told:
                self.notify("The chat model couldn't be loaded again after a picture or "
                            "video. It's tried again after the next one. Right-click the "
                            "icon for the log.")
            self._problem_told = dot == PROBLEM
            time.sleep(1)

    # ---------- the menu ----------

    def _menu(self, pystray):
        item, links = pystray.MenuItem, self.links

        def copy(key):
            return lambda icon, _item: self._copy(links[key])
        items = []
        if "page" in links:
            items.append(item("Open the opStudio page",
                              lambda icon, _item: webbrowser.open(links["page"]),
                              default=True))           # also what a left click does
        for key, label in (("network", "Copy the page's address for other devices"),
                           ("chat", "Copy the chat API address"),
                           ("pictures", "Copy the images API address")):
            if key in links:
                items.append(item(label, copy(key)))
        items.append(item("Open the log", lambda icon, _item: self._open_log(),
                          default="page" not in links))
        items += [pystray.Menu.SEPARATOR,
                  item("Quit opStudio", lambda icon, _item: self._quit())]
        return pystray.Menu(*items)

    def _copy(self, text):
        try:
            subprocess.run(["clip"], input=text.encode("ascii"), check=True, timeout=10,
                           **no_window())
            self.notify(f"Copied: {text}")
        except (OSError, subprocess.SubprocessError) as e:
            self.notify(f"Couldn't copy it ({e}). The address is {text}")

    def _open_log(self):
        try:
            os.startfile(paths.LOGS / "headless.log")
        except OSError as e:
            self.notify(f"Couldn't open the log: {e}")

    def _quit(self):
        """Stop everything at once, even halfway through loading: so no waiting for the
        engines' locks, just end their processes and this one."""
        from . import __main__ as launcher
        print("⏹ Stopped from the tray icon.", flush=True)
        self._hide()
        backend = getattr(self.engine, "backend", None)
        for proc in (getattr(backend, "proc", None), getattr(self.images, "proc", None)):
            try:
                if proc is not None:
                    proc.terminate()
            except OSError:
                pass
        if "page" in self.links:
            launcher._clear_running()
        os._exit(0)

    def _hide(self):
        icon, self.icon = self.icon, None
        if icon is not None:
            try:
                icon.visible = False
            except Exception:
                pass
