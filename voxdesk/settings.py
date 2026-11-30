"""Safe local UI state; audio is stored separately in profile WAV files."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from subprocess import list2cmdline

FAST_PREVIEW = (Path(__file__).resolve().parents[2] / "Fast.preview").is_file()
APP = "VoxDesk-DeepFilterNet3-Fast" if FAST_PREVIEW else "VoxDesk"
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
    preset: str = "balanced"
    theme: str = "system"
    setup_seen: bool = False
    advanced: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Settings:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(obj, dict):
                return cls()
            allowed = {f.name for f in fields(cls)}
            settings = cls(**{k: v for k, v in obj.items() if k in allowed and
                              ((k == "advanced" and isinstance(v, dict)) or
                               (k == "setup_seen" and type(v) is bool) or
                               (k not in {"advanced", "setup_seen"} and isinstance(v, str)))})
            if settings.profile and not ID.fullmatch(settings.profile):
                settings.profile = ""
            if settings.preset not in {"low", "balanced", "strong", "custom"}:
                settings.preset = "balanced"
            if settings.theme not in {"system", "light", "dark"}:
                settings.theme = "system"
            return settings
        except (ValueError, TypeError, OSError):
            return cls()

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
