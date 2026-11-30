from types import SimpleNamespace

from voxdesk import vbcable as vb


def device(name, ins, outs, api="Windows WASAPI"):
    return SimpleNamespace(name=name, inputs=ins, outputs=outs, api=api)


def test_ks_render_pin_requires_the_base_cable_recording_endpoint():
    assert vb.is_ks_render(device("Output (VB-Audio Point)", 0, 16, "Windows WDM-KS"))
    assert not vb.is_ks_render(device("Input (VB-Audio Point)", 16, 0, "Windows WDM-KS"))
    assert not vb.is_ks_render(device("Line Out (Virtual Cable 1)", 0, 2, "Windows WDM-KS"))


def test_detect_only_base_wasapi_pair():
    rows = {
        "target": device("CABLE Input (2- VB-Audio Virtual Cable)", 0, 2),
        "recording": device("CABLE Output (VB-Audio Virtual Cable)", 2, 0),
        "a": device("CABLE-A Input (VB-Audio Cable A)", 0, 2),
        "bad": device("CABLE Input (Lookalike)", 0, 2),
        "16ch": device("CABLE In 16 Ch (VB-Audio Virtual Cable)", 0, 16),
        "otherhost": device("CABLE Input (VB-Audio Virtual Cable)", 0, 2, "MME"),
        "dir": device("CABLE Input (VB-Audio Virtual Cable)", 2, 0),
    }
    r, c = vb.endpoints(rows)
    assert r == ["target"] and c == ["recording"]
