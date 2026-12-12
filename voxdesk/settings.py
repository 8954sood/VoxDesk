"""Safe local UI state; audio is stored separately in profile WAV files."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from subprocess import list2cmdline

APP = "VoxDesk"
ID = re.compile(r"^[0-9a-f]{32}$")
STARTUP = r"Software\Microsoft\Windows\CurrentVersion\Run"


def data_dir() -> Path:
    if os.environ.get("VOXDESK_DATA_DIR"):
        return Path(os.environ["VOXDESK_DATA_DIR"]).expanduser()
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / APP
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / APP


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def json_write(path: Path, payload: object) -> None:
    atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))


@dataclass
class Settings:
    input_device: str = ""
    output_device: str = ""
    profile: str = ""
    profile48: str = ""
    voice_model: str = "voxlock16"
    preset: str = "balanced"
    theme: str = "system"
    noise_model: str = "standard"
    config_version: int = 2
    setup_seen: bool = False
    advanced: dict = field(default_factory=dict)

    preset48: str = "custom"
    noise_model48: str = "standard"
    advanced48: dict = field(default_factory=dict)

    @property
    def active_preset(self):
        return self.preset48 if self.voice_model == "native48" else self.preset

    @property
    def active_noise(self):
        return self.noise_model48 if self.voice_model == "native48" else self.noise_model

    @property
    def active_options(self):
        return self.advanced48 if self.voice_model == "native48" else self.advanced

    def processing(self, **change):
        suffix = "48" if self.voice_model == "native48" else ""
        return replace(self, **{name + suffix: value for name, value in change.items()})

    @classmethod
    def fast_defaults(cls) -> Settings:
        return cls(preset="custom", advanced={"custom": dict(
            device="cpu", precision="int8", threads=2, chunk_ms=8, buffer_ms=0,
            denoise=True, low_latency_denoise=True, short_output_period=True, clarity=False,
        )})

    @classmethod
    def load(cls, path: Path) -> Settings:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(obj, dict):
                return cls.fast_defaults()
            allowed = {f.name for f in fields(cls)}
            settings = cls(**{k: v for k, v in obj.items() if k in allowed and
                              ((k in {"advanced", "advanced48"} and isinstance(v, dict)) or
                               (k == "setup_seen" and type(v) is bool) or
                               (k == "config_version" and type(v) is int) or
                               (k not in {"advanced", "advanced48", "setup_seen", "config_version"} and isinstance(v, str)))})
            for preset in (*settings.advanced.values(), *settings.advanced48.values()):
                if isinstance(preset, dict):
                    preset.pop("exclusive_input", None)
                    preset.pop("super_resolution", None)
            if settings.profile and not ID.fullmatch(settings.profile):
                settings.profile = ""
            if not ID.fullmatch(settings.profile48):
                settings.profile48 = ""
            if settings.voice_model not in {"voxlock16", "native48"}:
                settings.voice_model = "voxlock16"
            if settings.preset not in {"low", "balanced", "strong", "custom"}:
                settings.preset = "balanced"
            if settings.noise_model not in {"standard", "low_latency"}:
                settings.noise_model = "standard"
            for options in settings.advanced48.values():
                if isinstance(options, dict) and options.get("device") == "gpu":
                    options["device"] = "cpu"
            if settings.preset48 not in {"low", "balanced", "strong", "custom"}:
                settings.preset48 = "custom"
            if settings.noise_model48 not in {"standard", "low_latency"}:
                settings.noise_model48 = "standard"
            if settings.theme not in {"system", "light", "dark"}:
                settings.theme = "system"
            return settings
        except (ValueError, TypeError, OSError):
            return cls.fast_defaults()

    def save(self, path: Path) -> None:
        json_write(path, asdict(self))


def startup_state() -> bool:
    if sys.platform != "win32":
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, STARTUP) as key:
            return bool(winreg.QueryValueEx(key, APP)[0])
    except OSError:
        return False


def startup_command() -> str:
    launcher = os.environ.get("VOXDESK_LAUNCHER")
    if launcher and Path(launcher).is_absolute() and Path(launcher).is_file():
        return list2cmdline([launcher, "--tray"])
    if getattr(sys, "frozen", False):
        return list2cmdline([sys.executable, "--tray"])
    return list2cmdline([sys.executable, "-m", "voxdesk", "--tray"])


def set_startup(enable: bool) -> None:
    if sys.platform != "win32":
        return
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, STARTUP, 0, winreg.KEY_SET_VALUE) as key:
        if enable:
            winreg.SetValueEx(key, APP, 0, winreg.REG_SZ, startup_command())
        else:
            try:
                winreg.DeleteValue(key, APP)
            except FileNotFoundError:
                pass


def migrate_startup():
    """Keep a previously enabled Windows startup entry pointing to the single installed app."""
    import winreg
    from .upgrade import PREVIEW

    launcher = os.environ.get("VOXDESK_LAUNCHER")
    if not launcher or Path(launcher).name.lower() != "voxdesk.exe":
        return
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, STARTUP, 0, winreg.KEY_READ | winreg.KEY_SET_VALUE)
    except (FileNotFoundError, PermissionError):
        return
    with key:
        previous = {}
        for name in (APP, PREVIEW):
            try:
                value, kind = winreg.QueryValueEx(key, name)
            except FileNotFoundError:
                continue
            if kind == winreg.REG_SZ and re.fullmatch(r'(?:"[^"]*\\VoxDesk\.exe"|[^"]*\\VoxDesk\.exe) --tray', value, re.I):
                previous[name] = value
        if previous:
            command = startup_command()
            if previous.get(APP) != command:
                winreg.SetValueEx(key, APP, 0, winreg.REG_SZ, command)
            if PREVIEW in previous:
                winreg.DeleteValue(key, PREVIEW)
