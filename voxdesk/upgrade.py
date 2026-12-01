"""Upgrade the existing portable profiles to the single VoxDesk edition."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import uuid

from .model_store import ModelStore, PRECISIONS, REVISION
from .profiles import ProfileStore
from .settings import Settings, atomic_write

PREVIEW = "VoxDesk-DeepFilterNet3-Fast"


def _merge_profiles(source, target):
    """Keep both versions of a changed profile; retry with the same destination ID."""
    old = ProfileStore(source)
    current = ProfileStore(target)
    merged = list(current.items)
    mapping = {}
    for profile in old.items:
        keys = [take.key for take in profile.takes] + list(profile.archived)
        files = {key: old.path(profile.key, key) for key in keys if old.path(profile.key, key).is_file()}
        key = profile.key
        existing = current.get(key)

        def compatible(dest):
            for take, path in files.items():
                other = current.path(dest, take)
                if other.exists() and other.read_bytes() != path.read_bytes():
                    return False
            return True

        if (existing and existing != profile) or not compatible(key):
            key = uuid.uuid5(uuid.NAMESPACE_URL, f"voxdesk:fast-profile:{profile.key}").hex
        imported = replace(profile, key=key)
        existing = current.get(key)
        if (existing and existing != imported) or not compatible(key):
            raise ValueError("이전 Fast 프로필과 현재 프로필을 병합할 수 없습니다.")
        for take, path in files.items():
            dest = current.path(key, take)
            if not dest.exists():
                atomic_write(dest, path.read_bytes())
        if not existing:
            merged.append(imported)
        mapping[profile.key] = key
    if merged != current.items:
        current._save(merged)
    return mapping


def _settings_object(blob):
    try:
        data = json.loads(blob)
    except (UnicodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def prepare(root: Path, preview: Path | None):
    """Called under the application lock. Write the settings version only after all imports succeed."""
    path = root / "settings.json"
    before = path.read_bytes() if path.is_file() else None
    if before is not None:
        raw = _settings_object(before)
        version = raw.get("config_version") if raw else None
        if type(version) is int and version >= 2:
            return
    chosen = Settings.load(path)
    if before is not None and not (root / "settings.before-1.0.9.json").exists():
        atomic_write(root / "settings.before-1.0.9.json", before)

    previous = preview / "settings.json" if preview else None
    has_preferences = previous and previous.is_file() and _settings_object(previous.read_bytes())
    if preview and preview.is_dir():
        mapping = _merge_profiles(preview / "profiles", root / "profiles")
        if has_preferences:
            preview_settings = Settings.load(previous)
            preview_settings.profile = mapping.get(preview_settings.profile, chosen.profile)
            chosen = preview_settings
        cache = preview / "models" / REVISION
        models = ModelStore(root, cache)
        for precision in PRECISIONS:
            if any((cache / n).is_file() and not (models.root / n).is_file() for n in models.names(precision)):
                models.prepare(precision, online=False)

    if not has_preferences:
        prior = chosen.advanced.get(chosen.preset, {})
        preserved = {k: prior[k] for k in ("device", "precision", "input_gain_db", "output_gain_db", "clarity")
                     if isinstance(prior, dict) and k in prior}
        defaults = Settings.fast_defaults().advanced["custom"]
        chosen.advanced["custom"] = {**defaults, **preserved}
        chosen.preset = "custom"
    chosen.save(path)
