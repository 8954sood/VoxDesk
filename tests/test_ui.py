from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import threading
import time
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from voxdesk import engine as api
from voxdesk import ui
from voxdesk.profiles import ProfileStore, load_audio
from voxdesk.settings import Settings, startup_command


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, condition, timeout=2):
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= end:
            raise AssertionError("Qt event did not arrive")
        app.processEvents()
        time.sleep(0.008)
    app.processEvents()


def audible():
    n = 4 * 16000
    i = np.arange(n)
    return (0.08 * np.sin(2 * np.pi * i * 151 / 16000)
            * ((i % 5040) < 3800)).astype(np.float32)


class FakeEngine:
    def __init__(self):
        self.started = []
        self.state = "stopped"
        self.enter = threading.Event()
        self.exit = threading.Event()
        self.delay = False
        self.stops = 0
        self.capture = False

    def start(self, i, o, refs, cfg, *, expected=None):
        self.started.append((i, o, refs, cfg, expected))
        self.enter.set()
        if self.delay:
            assert self.exit.wait(timeout=3)
        else:
            self.state = "running"

    def stop(self):
        self.stops += 1
        self.state = "stopped"
        self.exit.set()

    def status(self):
        return dict(state=self.state, provider="CPU", error="", latency_ms=37.0,
                    input_db=-13, output_db=-21, underruns=0, dropped=0)

    def begin_test(self, seconds=10):
        assert self.state == "running" and seconds == 10
        self.capture = True

    def end_test(self):
        self.capture = False
        return np.full(48_000, .03, np.float32), np.full(48_000, .02, np.float32)


@pytest.fixture
def desk(monkeypatch, tmp_path, app):
    e = FakeEngine()
    microphone = api.Device(11, "Microphone (Blue USB)", 1, 0, "Windows WASAPI", 48000)
    fake_mic = api.Device(12, "CABLE Output (VB-Audio Virtual Cable)", 2, 0, "Windows WASAPI", 48000)
    speaker = api.Device(13, "Headphones (Realtek)", 0, 2, "Windows WASAPI", 48000)
    cable = api.Device(14, "CABLE Input (VB-Audio Virtual Cable)", 0, 2, "Windows WASAPI", 48000)
    rows = [microphone, fake_mic, speaker, cable]
    monkeypatch.setattr(api, "devices", lambda **_: rows[:])
    monkeypatch.setattr(api, "gpu_available", lambda: False)
    w = ui.MainWindow(Path("/models"), settings_dir=tmp_path, engine=e,
                      model_store=SimpleNamespace(root=Path("/models"), ready=lambda _: True,
                                                  prepare=lambda *a, **kw: True))
    w.show()
    wait(app, lambda: w.selected_output() is not None)
    yield w, e, rows
    w.poll.stop()
    w.refresh_timer.stop()
    w.hooks.unregister()
    if not w.exiting:
        e.stop()
    w.hide()
    w.deleteLater()
    app.processEvents()


def register(desk):
    w, e, _rows = desk
    pid = w.profiles.create("게임용")
    t1 = w.profiles.add(pid, "내 목소리 1", audible())
    t2 = w.profiles.add(pid, "내 목소리 2", audible() * .65)
    w.refresh_profiles(pid)
    return pid, t1, t2


def test_profiles_atomic_multiple_take_persistence_and_rejections(tmp_path):
    s = ProfileStore(tmp_path)
    key = s.create("  병준  게임 ")
    with pytest.raises(ValueError):
        s.add(key, "too short", np.zeros(1000, np.float32))
    with pytest.raises(ValueError):
        s.add(key, "silent", np.zeros(4 * 16000, np.float32))
    ok = s.add(key, "sample", audible())
    other = s.add(key, "second", audible() / 2)
    s.select(key, other.key)
    remembered = ProfileStore(tmp_path)
    assert remembered.get(key).name == "병준 게임"
    assert remembered.selected_take(key).key == other.key
    assert len(remembered.reference(key)) == len(audible())
    with pytest.raises(ValueError):
        remembered.path("../not_a_profile", ok.key)
    remembered.remove_take(key, other.key)
    assert remembered.selected_take(key).key == ok.key
    assert not remembered.path(key, other.key).exists()


def test_no_automatic_capture_and_start_with_stable_route(desk, app, tmp_path):
    w, e, _ = desk
    p, t1, t2 = register(desk)
    assert not e.started
    assert w.out_meter.value() == 0
    assert w.selected_input().index == 11
    assert w.selected_output().index == 14
    assert len(w.preview_options()) == 2 and "Headphones" in w.preview_options()[1][0]
    assert len(w.references()) == 2
    w.profiles.select(p, t1.key)
    assert w.references() == [w.profiles.path(p, t1.key)]
    w.toggle.click()
    wait(app, lambda: "분리 중" in w.state.text())
    assert e.started[0][:2] == (11, 14)
    assert e.started[0][4] == ("Microphone (Blue USB)", "Windows WASAPI",
                                "CABLE Input (VB-Audio Virtual Cable)", "Windows WASAPI")
    assert "37 ms" in w.timing.text()
    assert w.in_meter.value() != 0
    w.toggle.click()
    wait(app, lambda: not w.busy_mode)
    assert not w.requested
    assert w.out_meter.value() == 0
    remembered = Settings.load(tmp_path / "settings.json")
    assert remembered.profile == p
    assert "enabled" not in (tmp_path / "settings.json").read_text()


def test_cancel_start_ignores_late_completion(desk, app):
    w, e, _ = desk
    register(desk)
    e.delay = True
    w.toggle.click()
    wait(app, e.enter.is_set)
    w.toggle.click()
    wait(app, lambda: not w.busy_mode)
    assert not w.requested
    assert e.stops >= 1 and e.state == "stopped"
    assert "중지" in w.state.text()


def test_hotplug_never_silently_selects_replacement(desk, app):
    w, e, rows = desk
    original = w.settings.input_device
    rows[0] = api.Device(11, "Replacement device", 1, 0, "Windows WASAPI", 48000)
    w.refresh_devices()
    wait(app, lambda: w.selected_input() is None)
    assert w.settings.input_device == original
    w.toggle.click()
    assert not e.started and "실제 입력" in w.statusline.text()


def test_preview_rejects_any_configured_output_and_virtual_names(desk):
    w, e, rows = desk
    preview = ui.Playback()
    with pytest.raises(ValueError):
        preview.prepare(audible(), 16000, rows[3])
    with pytest.raises(ValueError):
        preview.prepare(audible(), 16000, rows[2], forbidden=13)
    assert callable(preview.prepare(audible(), 16000, rows[2], forbidden=14))


def test_file_compare_and_live_mic_use_distinct_paths(desk, app, monkeypatch, tmp_path):
    w, e, _ = desk
    p, *_ = register(desk)
    mock = Mock(return_value=(audible(), audible() / 2))
    monkeypatch.setattr(api, "file_separate", mock)
    file = ui.TestDialog(w, "file")
    mix = tmp_path / "mix.wav"
    file.mixture_path = mix
    file.start()
    wait(app, lambda: file.raw is not None)
    assert mock.called
    assert mock.call_args.args[0] == mix
    assert mock.call_args.args[1] == w.references()
    assert file.sr == 48000 and file.play_raw.isEnabled()
    file.reject()
    e.state = "running"
    mic = ui.TestDialog(w, "mic")
    mic.start()
    assert e.capture
    mic.finish_live()
    assert not e.capture and mic.raw.shape == (48000,) and mic.sr == 48000
    assert mock.call_count == 1
    mic.reject()


def test_invalid_persisted_config_and_startup_escaping(desk, monkeypatch, tmp_path):
    w, e, _ = desk
    w.settings.preset = "custom"
    w.settings.advanced["custom"] = {"threads": 9999, "buffer_ms": -3, "precision": "doesntexist",
                                       "device": "nvidia", "input_gain_db": float("nan"),
                                       "output_gain_db": 6.0, "denoise": "on"}
    cfg = w.config()
    assert cfg.threads == api.PRESETS["balanced"].threads
    assert cfg.output_gain_db == 6.0
    assert cfg.input_gain_db == api.PRESETS["balanced"].input_gain_db
    launcher = tmp_path / "My App" / "VoxDesk.exe"
    launcher.parent.mkdir()
    launcher.touch()
    monkeypatch.setenv("VOXDESK_LAUNCHER", str(launcher))
    assert startup_command() == f'"{launcher}" --tray'


def test_new_inputs_invalidate_old_file_comparison(desk, app, monkeypatch, tmp_path):
    w, _, _ = desk
    register(desk)
    monkeypatch.setattr(api, "file_separate", lambda *args, **kwargs: (audible(), audible() / 2))
    d = ui.TestDialog(w, "file")
    d.mixture_path = tmp_path / "first.wav"
    d.start()
    wait(app, lambda: d.raw is not None)
    assert d.save.isEnabled()
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(tmp_path / "second.wav"), ""))
    d.choose_mix()
    assert not d.save.isEnabled()
    assert not d.play_raw.isEnabled()
    assert d.mixture_path.name == "second.wav"
    d.reject()


def test_korean_onnx_file_test_end_to_end(desk, app, monkeypatch, tmp_path):
    models = os.environ.get("VOXDESK_UI_TEST_MODELS")
    sample = os.environ.get("VOXDESK_UI_TEST_KO_SAMPLE")
    mixture = os.environ.get("VOXDESK_UI_TEST_KO_MIX")
    if not all((models, sample, mixture)):
        pytest.skip("set VOXDESK_UI_TEST_MODELS, VOXDESK_UI_TEST_KO_SAMPLE and VOXDESK_UI_TEST_KO_MIX")
    w, _, _ = desk
    w.model_dir = Path(models)
    pid = w.profiles.create("한국어 실험")
    first = w.profiles.add(pid, "Korean stem", load_audio(Path(sample)))
    w.refresh_profiles(pid)
    w.profiles.select(pid, first.key)
    d = ui.TestDialog(w, "file")
    d.mixture_path = Path(mixture)
    d.start()
    wait(app, lambda: not d.busy, timeout=65)
    assert d.raw is not None, d.status.text()
    assert len(d.raw) == len(d.clean) and np.isfinite(d.clean).all()
    assert np.std(d.clean) > .001 and np.std(d.raw - d.clean) > .001
    saved = tmp_path / "Korean-result.wav"
    monkeypatch.setattr(ui.QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(saved), ""))
    d.save_clean()
    assert saved.exists()
    import soundfile as sf
    saved_audio, rate = sf.read(saved, dtype="float32")
    assert rate == 48000
    np.testing.assert_allclose(saved_audio, d.clean, atol=.00004)
    d.reject()


def test_close_file_dialog_cancels_inference_and_ignores_late_result(desk, app, monkeypatch, tmp_path):
    w, _, _ = desk
    register(desk)
    started, stopped = threading.Event(), threading.Event()

    def simulate_file(*_, cancel, output_rate):
        started.set()
        for _ in range(300):
            if cancel():
                stopped.set()
                raise InterruptedError("cancelled")
            time.sleep(.005)
        raise AssertionError("cancel callback was never raised")

    monkeypatch.setattr(api, "file_separate", simulate_file)
    d = ui.TestDialog(w, "file")
    d.mixture_path = tmp_path / "first.wav"
    d.start()
    wait(app, started.is_set)
    d.reject()
    wait(app, stopped.is_set)
    assert d.raw is None and d.clean is None


def test_first_run_download_button_and_offline_reopen(app, monkeypatch, tmp_path):
    import hashlib
    import io
    from voxdesk import model_store as ms

    payloads = {"enroll.onnx": b"enroll", "chunk_int8.onnx": b"weights"}
    monkeypatch.setattr(ms, "ASSETS", {
        name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in payloads.items()
    })
    monkeypatch.setattr(api, "devices", lambda **_: [])
    monkeypatch.setattr(api, "gpu_available", lambda: False)
    requests = []
    def fetch(url):
        name = url.split("/")[-1].split("?")[0]
        requests.append(name)
        return io.BytesIO(payloads[name])
    root = tmp_path / "data"
    first = ms.ModelStore(root, fetch=fetch)
    second = ms.ModelStore(root, fetch=lambda _: pytest.fail("offline restart tried network"))
    for fresh, store in ((True, first), (False, second)):
        e = FakeEngine()
        w = ui.MainWindow(tmp_path / "no-bundled-model", settings_dir=root, engine=e, model_store=store)
        w.show()
        wait(app, lambda: w.model_event is None)
        assert w.model_panel.isVisible() == fresh
        if fresh:
            assert not requests
            assert not w.file_test.isEnabled()
            w.toggle.click()
            assert not e.started
            assert w.model_button.text() == "모델 설정 열기"
            w.model_button.click()
            assert not requests
            w.settings_dialog.setup.model_btn.click()
            wait(app, lambda: w.model_event is None)
            assert requests == ["enroll.onnx", "chunk_int8.onnx"]
            w.settings_dialog.done_btn.click()
        assert w.file_test.isEnabled()
        assert not e.started and not w.requested
        assert not w.model_panel.isVisible()
        w.poll.stop()
        w.refresh_timer.stop()
        w.hooks.unregister()
        w.hide()
        w.deleteLater()
        app.processEvents()


def test_setup_is_explicit_and_remembers_skip(desk, app, monkeypatch):
    from voxdesk import vbcable
    window, engine, _ = desk
    monkeypatch.setattr(vbcable, "install", lambda *a, **k: pytest.fail("ran automatically"))
    window.first_setup()
    assert window.settings_dialog.isVisible()
    assert window.settings_dialog.setup.cable_summary.text() == "VB-CABLE 연결됨"
    assert not window.settings_dialog.setup.cable_btn.isEnabled()
    assert not engine.started
    window.settings_dialog.done_btn.click()
    wait(app, lambda: window.settings_dialog is None)
    assert Settings.load(window.settings_path).setup_seen
    window.first_setup()
    assert window.settings_dialog is None
    window.settings_btn.click()
    assert window.settings_dialog.isVisible()
    assert window.settings_dialog.current_page == "general"
    window.settings_dialog.done_btn.click()


def test_setup_install_decline_then_explicit_install_and_detect(desk, app, monkeypatch):
    from voxdesk import vbcable
    window, engine, rows = desk
    original = rows[:]
    rows[:] = [rows[0], rows[2]]
    window.cable_available = True
    monkeypatch.setattr(vbcable, "driver_registered", lambda: False)
    window.refresh_devices()
    wait(app, lambda: window.cable_state == "missing")
    window.open_model_settings()
    dialog = window.settings_dialog.setup
    assert dialog.cable_btn.isEnabled()
    responses = iter([ui.QMessageBox.StandardButton.No, ui.QMessageBox.StandardButton.Yes])
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *a, **k: next(responses))
    called = []
    def vendor(hwnd, **kw):
        assert hwnd
        called.append(hwnd)
        rows[:] = original
        return "reboot"
    monkeypatch.setattr(vbcable, "install", vendor)
    dialog.cable_btn.click()
    assert not called and window.cable_event is None
    dialog.cable_btn.click()
    wait(app, lambda: window.cable_state == "ready" and window.cable_event is None)
    assert len(called) == 1 and not dialog.cable_btn.isEnabled()
    assert window.selected_output().index == 14 and not engine.started
    dialog.window.settings_dialog.done_btn.click()


def test_setup_chooses_precision_and_downloads_only_that_one(app, monkeypatch, tmp_path):
    from voxdesk import model_store as ms
    import hashlib
    import io
    models = {n: n.encode() for n in ms.ASSETS}
    monkeypatch.setattr(ms, "ASSETS", {n: (len(v), hashlib.sha256(v).hexdigest()) for n, v in models.items()})
    monkeypatch.setattr(api, "devices", lambda **_: [])
    monkeypatch.setattr(api, "gpu_available", lambda: False)
    requested = []
    def fetch(url):
        n = url.split("/")[-1].split("?")[0]
        requested.append(n)
        return io.BytesIO(models[n])
    store = ms.ModelStore(tmp_path, fetch=fetch)
    engine = FakeEngine()
    w = ui.MainWindow(tmp_path / "not-here", settings_dir=tmp_path, engine=engine, model_store=store)
    w.show()
    w.first_setup()
    dialog = w.settings_dialog.setup
    wait(app, lambda: w.model_event is None)
    assert not requested
    dialog.precision.setCurrentIndex(dialog.precision.findData("fp16"))
    assert w.config().precision == "int8" and not requested
    dialog.model_btn.click()
    wait(app, lambda: w.model_event is None)
    assert requested == ["enroll_fp16.onnx", "chunk_fp16.onnx"] and w.model_ready()
    assert dialog.model_summary.text() == "FP16 사용 중"
    assert dialog.model_details.isHidden()
    assert Settings.load(w.settings_path).advanced["balanced"]["precision"] == "fp16"
    assert not engine.started
    dialog.window.settings_dialog.done_btn.click()
    w.poll.stop()
    w.refresh_timer.stop()
    w.hooks.unregister()
    w.hide()
    w.deleteLater()
    app.processEvents()


def test_ab_switch_uses_one_output_stream_without_restarting(monkeypatch):
    preview = ui.Playback()
    rate = 48000
    endpoint = api.Device(2, "Headphones", 0, 2, "Windows WASAPI", rate)
    frames = []
    opened = []
    class Sink:
        def __init__(self, **kwargs):
            opened.append(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def write(self, audio):
            frames.append(float(audio[-1, 0]))
            if len(frames) == 1:
                preview.choose(1)
    monkeypatch.setattr(api, "_sd", lambda: SimpleNamespace(
        query_devices=lambda index: dict(name="Headphones"), OutputStream=Sink))
    x = np.full(3600, .1, np.float32)
    y = np.full(3600, .5, np.float32)
    preview.choose(0)
    preview.prepare(x, rate, endpoint, processed=y)()
    assert len(opened) == 1
    assert frames == pytest.approx([.1, .5, .5])
    assert preview.position == 1
    np.testing.assert_allclose(x, np.full(3600, .1))
    np.testing.assert_allclose(y, np.full(3600, .5))


def test_compare_dialog_segment_changes_selected_waveform(desk, app):
    w, _, _ = desk
    d = ui.TestDialog(w, "mic")
    rate = 48000
    d.result(("work", d.epochs), (np.full(rate, .4), np.full(rate, .2), rate), None)
    assert d.source_group.checkedId() == 1 and d.waveform.wave.max() == pytest.approx(.5)
    d.play_raw.click()
    assert d.preview.take == 0 and d.waveform.wave.max() == pytest.approx(1.)
    assert d.play_time.text() == "00:00 / 00:01"
    d.reject()


def test_bundled_pretendard_faces_and_hangul(app):
    from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QRawFont
    assert ui.load_ui_font(app)
    assert QFontInfo(app.font()).family() == "Pretendard"
    for weight in (QFont.Weight.Normal, QFont.Weight.DemiBold, QFont.Weight.Bold):
        font = QFont(app.font())
        font.setWeight(weight)
        raw = QRawFont.fromFont(font)
        assert raw.isValid() and raw.familyName() == "Pretendard"
        assert all(raw.supportsCharacter(code) for code in (ord("V"), ord("한"), ord("글"), ord("값")))
    styles = QFontDatabase.styles("Pretendard")
    assert "Regular" in styles and "Bold" in styles and "SemiBold" in styles


def test_settings_one_window_draft_and_shortcuts(desk, app, monkeypatch):
    w, e, _ = desk
    old = w.settings.theme
    w.settings_btn.click()
    hub = w.settings_dialog
    assert hub.isVisible() and hub.current_page == "general"
    prefs = hub.preferences
    prefs.dark.setCurrentIndex(prefs.dark.findData("dark" if old != "dark" else "light"))
    hub.nav["processing"].click()
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    prefs.chunk.setCurrentIndex(prefs.chunk.findData(8))
    w.edit_profiles()
    assert w.settings_dialog is hub and hub.current_page == "profiles"
    w.toggle_run()
    assert not e.started and w.settings.theme == old
    assert prefs.dirty() and hub.save_btn.isEnabled()
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *a, **kw: ui.QMessageBox.StandardButton.No)
    hub.done_btn.click()
    assert w.settings_dialog is hub
    hub.save_btn.click()
    assert not prefs.dirty()
    assert w.settings.theme != old and w.config().chunk_ms == 8
    assert Settings.load(w.settings_path).advanced["custom"]["chunk_ms"] == 8
    w.open_model_settings()
    assert w.settings_dialog is hub and hub.current_page == "processing"
    hub.done_btn.click()
    assert w.settings_dialog is None
    w.profile_btn.click()
    assert w.settings_dialog.current_page == "profiles"
    w.settings_dialog.reject()


def test_settings_model_selection_does_not_overwrite_unsaved_draft(desk, app, monkeypatch):
    w, _, _ = desk
    w.open_model_settings()
    hub = w.settings_dialog
    wait(app, lambda: w.model_event is None)
    prefs = hub.preferences
    prefs.dark.setCurrentIndex(prefs.dark.findData("dark"))
    hub.setup.model_more.click()
    hub.setup.precision.setCurrentIndex(hub.setup.precision.findData("fp32"))
    notice = Mock()
    monkeypatch.setattr(ui.QMessageBox, "information", notice)
    hub.setup.model_btn.click()
    assert notice.call_count == 1 and prefs.dirty() and w.config().precision == "int8"
    hub.discard_btn.click()
    assert not prefs.dirty()
    hub.setup.model_btn.click()
    wait(app, lambda: w.model_event is None)
    assert w.config().precision == hub.setup.precision.currentData() == "fp32"
    assert not prefs.dirty()
    hub.done_btn.click()


def test_settings_profile_import_blocks_navigation_until_saved(desk, app, monkeypatch, tmp_path):
    w, e, _ = desk
    pid = w.profiles.create("게임용")
    w.refresh_profiles(pid)
    w.profile_btn.click()
    hub = w.settings_dialog
    work, release = threading.Event(), threading.Event()

    def load(_):
        work.set()
        assert release.wait(timeout=4)
        return audible()

    monkeypatch.setattr(ui, "load_audio", load)
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", lambda *a, **kw: (str(tmp_path / "sample.wav"), ""))
    hub.profiles.import_.click()
    wait(app, work.is_set)
    assert not hub.nav["general"].isEnabled()
    hub.reject()
    assert hub.isVisible()
    release.set()
    wait(app, lambda: not hub.profiles.recording)
    hub.nav["general"].click()
    assert hub.current_page == "general"
    hub.done_btn.click()
    assert len(w.profiles.get(pid).takes) == 1
    assert w.profile.currentData() == pid and not e.started


def test_settings_reset_does_not_erase_profile_or_devices(desk, app):
    w, _, _ = desk
    pid, _, _ = register(desk)
    w.settings.advanced = {"balanced": {"chunk_ms": 8}, "strong": {"denoise": True}}
    w.settings.theme = "dark"
    w.save()
    w.settings_btn.click()
    hub = w.settings_dialog
    hub.preferences.reset()
    hub.save_btn.click()
    saved = Settings.load(w.settings_path)
    assert saved.advanced == {} and saved.theme == "system"
    assert saved.profile == pid and w.profiles.get(pid).takes
    assert saved.input_device and saved.output_device
    hub.reject()


def test_voice_processing_scroll_and_main_model_shortcut(desk, app):
    w, _, _ = desk
    w.open_settings("processing")
    hub = w.settings_dialog
    assert list(hub.nav) == ["general", "profiles", "processing"]
    scroll = hub.pages["processing"]
    bar = scroll.verticalScrollBar()
    wait(app, lambda: bar.maximum() > 0)
    assert bar.value() == 0
    assert scroll.widget().isAncestorOf(hub.setup.model_card)
    assert scroll.widget().isAncestorOf(hub.preferences.tuning_start)
    labels = {button.text() for button in hub.findChildren(ui.QPushButton)}
    assert not {"가상 마이크", "분리 모델", "세부 조정"} & labels
    # Short window still scrolls with all ready cards collapsed.
    hub.resize(720, 420)
    app.processEvents()
    bar.setValue(bar.maximum())
    assert bar.value() > 0
    bar.setValue(0)
    hub.nav["general"].click()
    w.open_model_settings()
    wait(app, lambda: bar.value() > 0)
    assert hub.current_page == "processing"
    hub.reject()


def test_custom_is_seeded_once_and_builtins_stay_unchanged(desk, app):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.settings.advanced = {"balanced": {"precision": "fp32"}, "strong": {"chunk_ms": 16}}
    w.open_settings("processing")
    hub = w.settings_dialog
    prefs = hub.preferences
    assert not prefs.chunk.isEnabled()
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    assert prefs.chunk.isEnabled()
    assert prefs.chunk.currentData() == api.PRESETS["balanced"].chunk_ms
    prefs.chunk.setCurrentIndex(prefs.chunk.findData(8))
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("strong"))
    assert not prefs.chunk.isEnabled()
    assert prefs.chunk.currentData() == api.PRESETS["strong"].chunk_ms
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    assert prefs.chunk.currentData() == 8
    hub.save_btn.click()
    saved = Settings.load(w.settings_path)
    assert w.preset.currentData() == saved.preset == "custom"
    assert saved.advanced["custom"]["precision"] == "fp32"
    assert saved.advanced["custom"]["chunk_ms"] == 8
    assert w.config("balanced").precision == "fp32"
    hub.reject()
    wait(app, lambda: w.model_event is None)
    w.preset.setCurrentIndex(w.preset.findData("strong"))
    assert w.config().chunk_ms == api.PRESETS["strong"].chunk_ms
    wait(app, lambda: w.model_event is None)
    w.preset.setCurrentIndex(w.preset.findData("custom"))
    assert w.config().chunk_ms == 8 and w.config().precision == "fp32"


def test_legacy_active_tuning_becomes_custom_before_audio_starts(desk, app):
    base, _, _ = desk
    path = base.settings_path.parent / "legacy"
    Settings(preset="strong", advanced={
        "strong": {"precision": "fp32", "chunk_ms": 8, "denoise": True},
        "low": {"output_gain_db": 3},
    }).save(path / "settings.json")
    e = FakeEngine()
    w = ui.MainWindow(Path("/models"), settings_dir=path, engine=e, model_store=base.models)
    w.show()
    wait(app, lambda: w.model_event is None and w.selected_output() is not None)
    assert w.preset.currentData() == "custom" and w.config().prewarm
    assert w.config().chunk_ms == 8 and w.config().precision == "fp32" and w.config().denoise
    assert Settings.load(w.settings_path).advanced["low"]["output_gain_db"] == 3
    assert w.config("strong").chunk_ms == api.PRESETS["strong"].chunk_ms
    assert not e.started
    w.poll.stop()
    w.refresh_timer.stop()
    w.hooks.unregister()
    w.hide()
    w.deleteLater()
    app.processEvents()


def test_ready_sections_fold_independently_and_keep_attribution(desk, app):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.open_settings("processing")
    hub = w.settings_dialog
    cards = hub.setup
    assert cards.cable_summary.text() == "VB-CABLE 연결됨"
    assert cards.model_summary.text() == "INT8 사용 중"
    assert cards.cable_details.isHidden() and cards.model_details.isHidden()
    assert cards.cable_attribution.isVisible()
    assert ui.vbcable.LICENSING in cards.cable_attribution.text()
    cards.cable_more.click()
    assert cards.cable_details.isVisible() and cards.model_details.isHidden()
    cards.model_more.click()
    assert cards.cable_details.isVisible() and cards.model_details.isVisible()
    cards.cable_more.click()
    assert cards.cable_details.isHidden() and cards.model_details.isVisible()
    hub.reject()
    w.open_settings("processing")
    assert w.settings_dialog.setup.cable_details.isHidden()
    assert w.settings_dialog.setup.model_details.isHidden()
    w.settings_dialog.reject()


def test_missing_or_partial_sections_reopen_and_show_status(desk, app):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.open_settings("processing")
    hub = w.settings_dialog
    cards = hub.setup
    w.cable_state = "registered"
    w.models.ready = lambda _: False
    w.models.bytes_needed = lambda _: 122000000
    w.model_error = "다운로드에 실패했어요."
    hub.sync()
    assert cards.cable_more.isHidden() and cards.cable_details.isVisible()
    assert cards.rescan_btn.isEnabled() and cards.cable_attribution.isVisible()
    assert cards.model_more.isHidden() and cards.model_details.isVisible()
    assert cards.model_btn.isEnabled() and w.model_error in cards.model_status.text()
    hub.reject()


def test_engine_card_shows_effective_config_not_unsaved_draft(desk, app):
    w, _, _ = desk
    wait(app, lambda: w.model_event is None)
    w.preset.setCurrentIndex(w.preset.findData("strong"))
    w.open_settings("processing")
    hub = w.settings_dialog
    prefs = hub.preferences
    assert prefs.tuning_start.isAncestorOf(prefs.preset_select)
    assert prefs.tuning_start.isAncestorOf(prefs.dev)
    assert prefs.preset_select.currentText() == "강력한 분리"
    assert not any(label.text() in {"강력한 분리", "현재 프리셋"}
                   for label in prefs.tuning_start.findChildren(ui.QLabel))
    assert prefs.preset_summary.text().startswith("적용값")
    assert "모델 INT8" in prefs.preset_summary.text()
    before = prefs.preset_summary.text()
    prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
    prefs.chunk.setCurrentIndex(prefs.chunk.findData(8))
    prefs.buffer.setValue(20)
    assert prefs.preset_summary.text() == before
    hub.save_btn.click()
    assert "추론 청크 8 ms" in prefs.preset_summary.text()
    assert "추가 버퍼 20 ms" in prefs.preset_summary.text()
    hub.setup.model_more.click()
    hub.setup.precision.setCurrentIndex(hub.setup.precision.findData("fp32"))
    hub.setup.model_btn.click()
    assert "모델 FP32" in prefs.preset_summary.text()
    assert "추론 청크 8 ms" in prefs.preset_summary.text()
    wait(app, lambda: w.model_event is None)
    hub.reject()


def test_brand_icon_loads_at_shell_and_tray_sizes(desk):
    from PySide6.QtCore import QSize

    w, _, _ = desk
    icon = w.windowIcon()
    assert not icon.isNull()
    sizes = {size.width() for size in icon.availableSizes()}
    assert {16, 24, 32, 48, 256} <= sizes
    for size in (16, 32, 256):
        image = icon.pixmap(QSize(size, size)).toImage()
        assert image.width() == size
        assert image.pixelColor(0, 0).alpha() == 0
        assert any(image.pixelColor(x, size // 2).name() == "#b1e453" for x in range(size))
    assert w.tray.icon().cacheKey() == icon.cacheKey()
