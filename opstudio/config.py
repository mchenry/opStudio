"""opstudio.ini: which model headless mode loads, and how.

An INI file (Python reads it without extra packages, and it allows # notes). The
commented template is opstudio.example.ini in the opStudio folder; headless mode
copies it to opstudio.ini the first time.
"""
import configparser
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import paths

CONFIG = paths.HOME / "opstudio.ini"
EXAMPLE = paths.ROOT / "opstudio.example.ini"


class ConfigError(Exception):
    """A problem with opstudio.ini, worded for the person editing it."""


@dataclass
class Settings:
    model: str
    file: str = ""
    context: int = 8192
    gpu_layers: int = -1
    vision: bool = True
    api_port: int = 8081
    page: str = "off"           # the opStudio page while headless: off, local or network
    ui_port: int = 7860
    username: str = "opstudio"
    password: str = ""
    path: Path = CONFIG

    @property
    def page_host(self):
        return "0.0.0.0" if self.page == "network" else "127.0.0.1"


MIN_PASSWORD = 8


def ensure(path=CONFIG):
    """Create opstudio.ini from the template if it doesn't exist. True if created."""
    path = Path(path)
    if path.exists():
        return False
    if EXAMPLE.exists():
        shutil.copyfile(EXAMPLE, path)
    else:
        path.write_text("[model]\nmodel =\n", encoding="utf-8")
    return True


def load(path=CONFIG):
    path = Path(path)
    cp = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), interpolation=None)
    try:
        with open(path, encoding="utf-8-sig") as f:    # -sig: files saved by Notepad
            cp.read_file(f)
    except FileNotFoundError:
        raise ConfigError(f"There's no config file at {path}.") from None
    except configparser.Error as e:
        raise ConfigError(f"{path.name} couldn't be read: {e}") from None

    def get(section, key, default=""):
        return cp.get(section, key, fallback=default).strip().strip('"').strip("'")

    def number(section, key, default, low, high):
        raw = get(section, key, str(default))
        try:
            value = int(raw)
        except ValueError:
            raise ConfigError(f"In {path.name}, [{section}] {key} must be a whole number, "
                              f"not “{raw}”.") from None
        if not low <= value <= high:
            raise ConfigError(f"In {path.name}, [{section}] {key} must be between {low} "
                              f"and {high}, not {value}.")
        return value

    model = get("model", "model")
    if not model:
        raise ConfigError(f"{path.name} doesn't say which model to load yet. Open it in a "
                          "text editor and fill in “model =” under [model] (the file "
                          "explains the choices).")
    vision_raw = get("model", "vision", "yes").lower()
    if vision_raw not in ("yes", "no", "true", "false", "1", "0", "on", "off"):
        raise ConfigError(f"In {path.name}, [model] vision must be yes or no, "
                          f"not “{vision_raw}”.")
    page = get("ui", "page", "off").lower()
    if page not in ("off", "local", "network"):
        raise ConfigError(f"In {path.name}, [ui] page must be off, local or network, "
                          f"not “{page}”.")
    username, password = get("ui", "username", "opstudio"), get("ui", "password")
    if page == "network":
        if not username:
            raise ConfigError(f"In {path.name}, [ui] username can't be empty when page = "
                              "network.")
        if len(password) < MIN_PASSWORD:
            raise ConfigError(
                f"In {path.name}, [ui] page = network opens the opStudio page to other "
                "computers, so it needs a password: set “password =” under [ui] to at "
                f"least {MIN_PASSWORD} characters (or use page = local or off).")
    return Settings(
        model=model, file=get("model", "file"),
        context=number("model", "context", 8192, 512, 1_048_576),
        gpu_layers=number("model", "gpu_layers", -1, -1, 1000),
        vision=vision_raw in ("yes", "true", "1", "on"),
        api_port=number("server", "api_port", 8081, 1, 65535),
        page=page, ui_port=number("ui", "port", 7860, 1, 65535),
        username=username, password=password,
        path=path)
