import shutil

import numpy as np
import pytest

from voxdesk.engine import EngineConfig
from voxdesk.profiles import ProfileStore
from voxdesk.settings import Settings, json_write
from voxdesk.upgrade import prepare


def settings(root):
    return Settings.load(root / "settings.json")


def test_clean_standard_install_enables_fast(tmp_path):
    initial = settings(tmp_path)
    prepare(tmp_path, None)
    saved = settings(tmp_path)
    assert saved == initial
    actual = EngineConfig(**saved.advanced[saved.preset]).checked()
    assert actual.use_low_latency_denoise and actual.short_output_period
    assert (actual.device, actual.precision, actual.threads) == ("cpu", "int8", 2)
    assert not (tmp_path / "settings.before-1.0.9.json").exists()


def test_standard_upgrade_keeps_explicit_device_and_gain(tmp_path):
    path = tmp_path / "settings.json"
    json_write(path, dict(preset="balanced", output_device="custom endpoint", theme="dark",
                          advanced={"balanced": dict(device="gpu", precision="fp16", output_gain_db=2)}))
    before = path.read_bytes()
    prepare(tmp_path, None)
    state = settings(tmp_path)
    cfg = EngineConfig(**state.advanced[state.preset])
    assert cfg.use_low_latency_denoise and (cfg.device, cfg.precision, cfg.output_gain_db) == ("gpu", "fp16", 2)
    assert (state.output_device, state.theme) == ("custom endpoint", "dark")
    assert (tmp_path / "settings.before-1.0.9.json").read_bytes() == before


def test_upgrade_preserves_both_recordings_and_resumes_after_interruption(tmp_path, monkeypatch):
    standard, fast = tmp_path / "standard", tmp_path / "preview"
    old = ProfileStore(standard / "profiles")
    pid = old.create("voice")
    tone = .07 * np.sin(np.arange(64000) * .05)
    first = old.replace_voice(pid, "first", tone)
    shutil.copytree(standard / "profiles", fast / "profiles")
    other = ProfileStore(fast / "profiles")
    second = other.replace_voice(pid, "second", tone / 2)
    json_write(fast / "settings.json", dict(profile=pid, theme="dark", output_device="VAC",
                                           preset="custom", advanced=Settings.fast_defaults().advanced))
    save = Settings.save
    with monkeypatch.context() as m:
        def fail(*args):
            raise OSError("interrupted")
        m.setattr(Settings, "save", fail)
        with pytest.raises(OSError, match="interrupted"):
            prepare(standard, fast)
    prepare(standard, fast)
    result = settings(standard)
    assert result.profile != pid and result.output_device == "VAC"
    combined = ProfileStore(standard / "profiles")
    assert len(combined.items) == 2
    assert combined.selected_take(pid) == first and combined.selected_take(result.profile) == second
    for take in (first, second):
        assert combined.path(result.profile, take.key).read_bytes() == other.path(pid, take.key).read_bytes()
    result.theme = "light"
    save(result, standard / "settings.json")
    prepare(standard, fast)
    assert settings(standard) == result


def test_unreadable_json_backed_up_and_fast_defaults_restored(tmp_path):
    preview = tmp_path / "preview"
    preview.mkdir()
    for folder in [tmp_path, preview]:
        (folder / "settings.json").write_bytes(b"{bad")
    prepare(tmp_path, preview)
    assert settings(tmp_path) == Settings.fast_defaults()
    assert (tmp_path / "settings.before-1.0.9.json").read_bytes() == b"{bad"
