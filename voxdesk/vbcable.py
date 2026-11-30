"""Recognize existing VB-Audio endpoints for compatible playback."""
import re

_RENDER = re.compile(r"^cable input\s*\(\s*(?:\d+\s*-\s*)?vb[- ]audio virtual cable\s*\)$", re.I)
_CAPTURE = re.compile(r"^cable output\s*\(\s*(?:\d+\s*-\s*)?vb[- ]audio virtual cable\s*\)$", re.I)


def is_ks_render(device):
    return ("WDM-KS" in device.api.upper() and device.outputs >= 2 and
            device.name.casefold().endswith("(vb-audio point)"))


def endpoints(devices):
    """Match only the base cable's standard pair, not A/B, 16ch or lookalikes."""
    render, capture = [], []
    for key, dev in devices.items():
        if "WASAPI" not in dev.api.upper():
            continue
        name = dev.name.strip()
        if dev.outputs > 0 and _RENDER.fullmatch(name):
            render.append(key)
        if dev.inputs > 0 and _CAPTURE.fullmatch(name):
            capture.append(key)
    return render, capture
