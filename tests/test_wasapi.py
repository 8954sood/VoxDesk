from types import SimpleNamespace

from voxdesk import engine


def test_only_virtual_render_pin_is_added_to_wasapi_choices(monkeypatch):
    sd = SimpleNamespace(query_hostapis=lambda: [{"name": "Windows WDM-KS"}, {"name": "Windows WASAPI"}],
                         query_devices=lambda: [dict(hostapi=api, name=name, max_input_channels=ins,
                                                     max_output_channels=outs, default_samplerate=48000)
                                               for api, name, ins, outs in [
                                                   (0, "Headphones", 0, 2),
                                                   (0, "CABLE Output (VB-Audio Point)", 16, 0),
                                                   (0, "Line Out (Virtual Cable 1)", 0, 2),
                                                   (1, "physical microphone", 1, 0)]])
    monkeypatch.setattr(engine, "sys", SimpleNamespace(platform="win32"))
    assert [d.index for d in engine._device_rows(sd)] == [2, 3]
