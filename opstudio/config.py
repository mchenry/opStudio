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
    load_at_start: bool = True  # the normal app loads the model when it starts, too
    image_model: str = ""       # headless: an image model to serve too (or instead)
    image_file: str = ""
    image_api_port: int = 8082  # headless: the OpenAI-compatible images API
    unload_chat: bool = False   # unload the chat model while a picture/video is made
    api_port: int = 8081
    page: str = "off"           # the opStudio page while headless: off, local or network
    ui_port: int = 7860
    username: str = "opstudio"
    password: str = ""
    https: str = "auto"         # auto = HTTPS when page = network; yes; no
    cert_file: str = ""         # your own certificate (else opStudio makes one)
    key_file: str = ""
    path: Path = CONFIG

    @property
    def page_host(self):
        return "0.0.0.0" if self.page == "network" else "127.0.0.1"

    @property
    def use_https(self):
        return self.https == "yes" or (self.https == "auto" and self.page == "network")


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


def load(path=CONFIG, headless=True):
    """Read opstudio.ini. headless=False (the normal app): an empty model is fine
    (nothing to load) and the [ui] page settings, headless-only, aren't checked."""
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

    # Only "file =" filled in (an easy slip): a file name works as the model too.
    model = get("model", "model") or get("model", "file")
    image_model = get("image", "model") or get("image", "file")
    if not model and not image_model and headless:
        raise ConfigError(f"{path.name} doesn't say which model to load yet. Open it in a "
                          "text editor and fill in “model =” under [model] (a chat model) "
                          "and/or under [image] (an image model); the file explains the "
                          "choices.")
    def yes_no(section, key, default="yes"):
        raw = get(section, key, default).lower()
        if raw not in ("yes", "no", "true", "false", "1", "0", "on", "off"):
            raise ConfigError(f"In {path.name}, [{section}] {key} must be yes or no, "
                              f"not “{raw}”.")
        return raw in ("yes", "true", "1", "on")
    page = get("ui", "page", "off").lower()
    if page not in ("off", "local", "network"):
        raise ConfigError(f"In {path.name}, [ui] page must be off, local or network, "
                          f"not “{page}”.")
    username, password = get("ui", "username", "opstudio"), get("ui", "password")
    if page == "network" and headless:
        if not username:
            raise ConfigError(f"In {path.name}, [ui] username can't be empty when page = "
                              "network.")
        if len(password) < MIN_PASSWORD:
            raise ConfigError(
                f"In {path.name}, [ui] page = network opens the opStudio page to other "
                "computers, so it needs a password: set “password =” under [ui] to at "
                f"least {MIN_PASSWORD} characters (or use page = local or off).")
    https = get("ui", "https", "auto").lower()
    https = {"true": "yes", "on": "yes", "1": "yes", "false": "no", "off": "no",
             "0": "no"}.get(https, https)
    if https not in ("auto", "yes", "no"):
        raise ConfigError(f"In {path.name}, [ui] https must be auto, yes or no, "
                          f"not “{https}”.")
    cert_file, key_file = get("ui", "cert_file"), get("ui", "key_file")
    if bool(cert_file) != bool(key_file):
        raise ConfigError(f"In {path.name}, [ui] cert_file and key_file go together: set "
                          "both (your own certificate) or neither (opStudio makes one).")
    return Settings(
        model=model, file=get("model", "file"),
        context=number("model", "context", 8192, 512, 1_048_576),
        gpu_layers=number("model", "gpu_layers", -1, -1, 1000),
        vision=yes_no("model", "vision"),
        load_at_start=yes_no("model", "load_at_start"),
        image_model=image_model, image_file=get("image", "file"),
        image_api_port=number("image", "api_port", 8082, 1, 65535),
        unload_chat=yes_no("image", "unload_chat", "no"),
        api_port=number("server", "api_port", 8081, 1, 65535),
        page=page, ui_port=number("ui", "port", 7860, 1, 65535),
        username=username, password=password,
        https=https, cert_file=cert_file, key_file=key_file,
        path=path)


def unload_chat(path=None):
    """The normal app: [image] unload_chat. No or broken opstudio.ini: False (the Chat
    tab reports what's wrong with it)."""
    try:
        return load(path or CONFIG, headless=False).unload_chat
    except ConfigError:
        return False
