"""Capture the real Qt widgets with demo Windows devices; no mic or network."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_SCALE_FACTOR", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PySide6.QtWidgets import QApplication, QStyleFactory
from voxdesk import engine as api, ui
from voxdesk.model_store import ModelStore
from voxdesk.profiles import load_audio
import numpy as np


class PreviewEngine:
    state = "stopped"
    def stop(self):
        self.state = "stopped"
    def status(self):
        return dict(state=self.state, provider="CPUExecutionProvider", input_db=-15.5,
                    output_db=-22.0, latency_ms=51.0, underruns=0, dropped=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--mixture", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    app.setStyle(QStyleFactory.create("Fusion"))
    assert ui.load_ui_font(app), "Bundled Pretendard could not be registered"
    app.setQuitOnLastWindowClosed(False)
    ui.apply_theme(app, "dark")
    devices = [
        api.Device(1, "USB Microphone (HyperX QuadCast)", 1, 0, "Windows WASAPI", 48000),
        api.Device(2, "CABLE Input (VB-Audio Virtual Cable)", 0, 2, "Windows WASAPI", 48000),
        api.Device(3, "CABLE Output (VB-Audio Virtual Cable)", 2, 0, "Windows WASAPI", 48000),
        api.Device(4, "헤드폰 (Realtek Audio)", 0, 2, "Windows WASAPI", 48000),
    ]
    api.devices = lambda **_: devices[:]
    api.gpu_available = lambda: False
    test_engine = PreviewEngine()
    def pump(ready):
        end = time.monotonic() + 25
        while not ready():
            app.processEvents()
            if time.monotonic() > end:
                raise RuntimeError("Preview UI timeout")
            time.sleep(.006)
        app.processEvents()
    def capture(w, name):
        w.show()
        app.processEvents()
        assert w.grab().save(str(args.out / (name + ".png")), "PNG")
    with tempfile.TemporaryDirectory(prefix="voxdesk-ui-demo-") as td:
        root = Path(td)
        store = SimpleNamespace(root=args.models, ready=lambda _: True, prepare=lambda *a, **k: True)
        w = ui.MainWindow(args.models, settings_dir=root/"configured", engine=test_engine, model_store=store)
        w.show()
        pump(lambda: w.selected_output() is not None)
        profile = w.profiles.create("게임용 · 내 목소리")
        if args.reference:
            sample = load_audio(args.reference)
        else:
            ticks = np.arange(4*16000) / 16000
            sample = (.14*np.sin(2*np.pi*180*ticks)*(np.sin(2*np.pi*2*ticks)**2)).astype(np.float32)
        w.profiles.replace_voice(profile, "등록 샘플", sample)
        capture(w, "VoxDesk-14-프로필-필요")
        preview = ui.TestDialog(w, "file")
        capture(preview, "VoxDesk-15-파일-선택-필요")
        preview.reject()
        w.refresh_profiles(profile)
        comparison = w.profiles.create("비교용 음성")
        w.profiles.replace_voice(comparison, "비교 샘플", sample)
        preview = ui.TestDialog(w, "file")
        preview.ref_source.setCurrentIndex(preview.ref_source.findData(comparison))
        capture(preview, "VoxDesk-17-파일-테스트-등록-프로필")
        preview.reject()
        w.requested = True
        test_engine.state = "running"
        w.status_update()
        w.guard_controls()
        capture(w, "VoxDesk-01-메인")
        ui.apply_theme(app, "light")
        capture(w, "VoxDesk-04-라이트")
        ui.apply_theme(app, "dark")
        test_engine.state = "stopped"
        w.requested = False
        w.status_update()
        w.guard_controls()
        if args.reference and args.mixture:
            # Actual VoxLock file separation on bundled test fixtures, no playback.
            t = ui.TestDialog(w, "file")
            t.mixture_path = args.mixture
            t.mix_display.setText("음성 비교 샘플.wav")
            t.out.setCurrentIndex(t.out.count()-1)
            t.update_controls()
            t.show()
            t.start()
            pump(lambda: not t.busy)
            assert t.clean is not None, t.status.text()
            capture(t, "VoxDesk-03-원본-분리-비교")
            t.reject()
        w.settings_btn.click()
        hub = w.settings_dialog
        capture(hub, "VoxDesk-06-일반")
        hub.nav["profiles"].click()
        capture(hub, "VoxDesk-07-음성-프로필")
        another = w.profiles.create("새 게임용 프로필")
        w.profiles.replace_voice(another, "마이크 녹음", sample)
        hub.profiles.refresh(another)
        hub.profiles.preview_out.setCurrentIndex(hub.profiles.preview_out.count() - 1)
        app.processEvents()
        profile_scroll = hub.pages["profiles"].verticalScrollBar()
        hub.profiles.edit_voice.click()
        capture(hub, "VoxDesk-12-음성-프로필-교체")
        hub.profiles.result(("record", another, "새 마이크 녹음"), sample, None)
        capture(hub, "VoxDesk-13-교체-확인")
        hub.profiles.cancel_replacement()
        profile_scroll.setValue(0)
        hub.nav["processing"].click()
        capture(hub, "VoxDesk-08-음성-처리-상단")
        hub.setup.cable_more.click()
        hub.setup.model_more.click()
        capture(hub, "VoxDesk-10-자세히-펼침")
        hub.setup.cable_more.click()
        hub.setup.model_more.click()
        scroll = hub.pages["processing"].verticalScrollBar()
        scroll.setValue(scroll.maximum())
        capture(hub, "VoxDesk-09-음성-처리-하단")
        scroll.setValue(0)
        prefs = hub.preferences
        prefs.preset_select.setCurrentIndex(prefs.preset_select.findData("custom"))
        prefs.apply()
        ui.apply_theme(app, "dark")
        capture(hub, "VoxDesk-11-사용자-설정")
        hub.reject()
        w.hide()
        devices.clear()
        first = ui.MainWindow(root/"not-bundled", settings_dir=root/"fresh", engine=PreviewEngine(),
                              model_store=ModelStore(root/"fresh"))
        first.show()
        first.first_setup()
        pump(lambda: first.model_event is None and first.cable_state != "checking")
        assert first.settings_dialog is not None
        # The screen shows the standard Windows button enabled. No installer runs.
        first.cable_available = True
        first.sync_settings()
        capture(first.settings_dialog, "VoxDesk-02-첫-설정")
        first.settings_dialog.reject()
        capture(first, "VoxDesk-16-모델-필요")
        for window in (w, first):
            window.poll.stop()
            window.readiness_timer.stop()
            window.refresh_timer.stop()
            window.hooks.unregister()
            window.hide()
    print(args.out)
if __name__ == "__main__":
    main()
