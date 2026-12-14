"""The normal app (opStudio.bat / start.bat) loads the model named in opstudio.ini
when it starts, in the background so the page opens at once.

Only if opstudio.ini exists, names a model and has load_at_start = yes (the
default). It never downloads at startup: a model that isn't here yet is reported
on the Chat tab instead. Problems never stop the app; they're shown on the Chat tab.
"""
import threading
from pathlib import Path

from . import catalog, config, headless


class StartupLoad:
    def __init__(self, engine, settings=None, error=None):
        self.engine = engine
        self.settings = settings
        self.error = error            # a problem with opstudio.ini itself
        self.busy = bool(settings)    # True until the background load has finished
        self.note = "⏳ Loading the model from `opstudio.ini`…" if settings else None
        self.loaded_path = None

    @classmethod
    def from_config(cls, engine_factory, path=None, api_port=None):
        """(engine, StartupLoad or None). engine_factory(api_port) makes the engine, so
        the config's api_port applies unless one was given on the command line."""
        path = Path(path) if path else config.CONFIG
        if not path.exists():
            return engine_factory(api_port or 8081), None
        try:
            settings = config.load(path, headless=False)
        except config.ConfigError as e:
            engine = engine_factory(api_port or 8081)
            return engine, cls(engine, error=str(e))
        engine = engine_factory(api_port or settings.api_port)
        if not settings.model or not settings.load_at_start:
            return engine, None
        return engine, cls(engine, settings)

    def start(self):
        if self.settings:
            threading.Thread(target=self._run, daemon=True, name="startup-load").start()

    def _run(self):
        s = self.settings
        try:
            model = headless.resolve_model(s, download=False)
            projector = catalog.find_projector(model) if s.vision else None
            layers = "all" if s.gpu_layers < 0 else s.gpu_layers
            self.note = (f"⏳ Loading **{model.name}** from `opstudio.ini` · context "
                         f"{s.context} · GPU layers: {layers}… (about a minute)")
            print(f"opstudio.ini: loading {model}", flush=True)
            self.engine.load(str(model), s.context, s.gpu_layers, projector)
            self.loaded_path = str(model)
            self.note = None
        except headless.IsImageModel:
            self.note = None        # an image model: nothing to load in the chat engine
            print("opstudio.ini: [model] names an image model; pick it on the Image tab.",
                  flush=True)
        except Exception as e:
            self.note = (f"⚠️ Couldn't load the model from `opstudio.ini`: {e}\n\n"
                         "Load one with the controls above, or fix `opstudio.ini` and "
                         "restart opStudio.")
            print(f"opstudio.ini: {e}", flush=True)
        finally:
            self.busy = False

    def status(self):
        """The Chat tab's status line, with what happened to the startup load."""
        if self.error:
            return (self.engine.status() + f"\n\n⚠️ `opstudio.ini` couldn't be used: "
                    f"{self.error}")
        if self.busy:
            return self.note
        if self.note:                               # it failed
            return self.engine.status() + "\n\n" + self.note
        if self.loaded_path and self.engine.model_path == self.loaded_path:
            return self.engine.status() + "\n\n_Loaded when opStudio started, from " \
                                          "`opstudio.ini`._"
        return self.engine.status()
