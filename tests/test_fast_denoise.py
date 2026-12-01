import numpy as np
import pytest

from voxdesk import engine


def test_early_synthesis_preserves_first_samples_and_emits_one_window_earlier():
    from types import SimpleNamespace
    from voxdesk.voxlock_core import FAST_SYNTHESIS_ADVANCE, GAIN, HOP, NFFT, WIN2, Stream

    class IdentityFrames:
        def run(self, _, inputs):
            windows = np.lib.stride_tricks.sliding_window_view(inputs["wav"][0], NFFT)[::HOP]
            return (windows * WIN2 / GAIN)[None], inputs["h"], inputs["c"]

    rng = np.random.default_rng(4)
    audio = rng.uniform(-.5, .5, HOP * 30 + 17).astype("float32")
    first_lengths = []
    for advance in (0, FAST_SYNTHESIS_ADVANCE):
        model = SimpleNamespace(enroll=SimpleNamespace(run=lambda *args: (0, 0, 0)),
                                chunk=IdentityFrames(), state=(1,), fixed_frames=None, synthesis_advance=advance)
        stream = Stream(model, audio)
        parts = [stream.push(audio[:8 * HOP])]
        first_lengths.append(len(parts[0]))
        parts.extend((stream.push(audio[8 * HOP:]), stream.finish_file()))
        np.testing.assert_allclose(np.concatenate(parts), audio, atol=2e-6)
    assert first_lengths[1] - first_lengths[0] == FAST_SYNTHESIS_ADVANCE


def test_fast_filter_requires_user_selection_noise_reduction_and_eight_ms():
    from dataclasses import replace
    cfg = engine.EngineConfig(denoise=True, chunk_ms=8, buffer_ms=0, low_latency_denoise=True)
    assert cfg.use_low_latency_denoise
    for changed in (dict(denoise=False), dict(chunk_ms=32), dict(buffer_ms=5), dict(low_latency_denoise=False)):
        assert not replace(cfg, **changed).use_low_latency_denoise
    with pytest.raises(ValueError):
        replace(cfg, low_latency_denoise="yes").checked()


@pytest.mark.parametrize("length", [37, 7013])
def test_static_file_graph_preserves_dynamic_tail_and_enrollment(length):
    import os
    from pathlib import Path
    from voxdesk.voxlock_core import HOP, FAST_SYNTHESIS_ADVANCE, VoxLock

    if not os.environ.get("VOXDESK_TEST_MODELS"):
        pytest.skip("set VOXDESK_TEST_MODELS")
    root = Path(os.environ["VOXDESK_TEST_MODELS"])
    t = np.arange(48000, dtype=np.float32) / 16000
    reference = (.12 * np.sin(2 * np.pi * 211 * t)).astype(np.float32)
    audio = reference[:length]
    outputs = []
    for fixed in (None, 1):
        stream = VoxLock(root, "int8", 2, fixed_frames=fixed, synthesis_advance=FAST_SYNTHESIS_ADVANCE).stream(reference)
        parts = [stream.push(audio[i:i + HOP], frames_per_run=1) for i in range(0, len(audio), HOP)]
        parts.append(stream.finish_file())
        outputs.append(np.concatenate(parts))
    assert len(outputs[0]) == len(outputs[1]) == len(audio)
    np.testing.assert_allclose(outputs[0], outputs[1], atol=3e-5, rtol=2e-4)


def test_dml_resident_speaker_rebinds_each_waveform_and_reset_state():
    import os
    from voxdesk.voxlock_core import HOP, FAST_SYNTHESIS_ADVANCE, VoxLock

    if not (os.environ.get("VOXDESK_TEST_MODELS") and os.environ.get("VOXDESK_TEST_DIRECTML")):
        pytest.skip("set VOXDESK_TEST_MODELS and VOXDESK_TEST_DIRECTML")
    model = VoxLock(os.environ["VOXDESK_TEST_MODELS"], "fp16", 1,
                    ["DmlExecutionProvider", "CPUExecutionProvider"], fixed_frames=1, synthesis_advance=FAST_SYNTHESIS_ADVANCE)
    t = np.arange(48000, dtype=np.float32) / 16000
    ref = (.12 * np.sin(2 * np.pi * 211 * t)).astype(np.float32)
    a, b = [engine.FixedVoice(model, ref, False) for _ in range(2)]
    assert a.inner.binding is not None, a.inner.binding_notice
    b.inner.binding = None
    raw = np.r_[np.zeros(HOP * 4, np.float32), ref[:HOP * 21]]
    for _ in range(2):
        waves = [np.concatenate([s.push(x) for x in np.split(raw, 25)]) for s in (a, b)]
        assert np.max(np.abs(waves[0])) > 1e-4
        np.testing.assert_allclose(waves[0], waves[1], atol=1e-6, rtol=2e-5)
        a.reset()
        b.reset()


def test_accelerated_filter_only_changes_opted_in_low_latency_pipeline():
    from dataclasses import replace
    from voxdesk.deepfilter import FAST_ADVANCE, synthesis_advance
    from voxdesk.engine import EngineConfig
    from voxdesk.voxlock_core import FAST_SYNTHESIS_ADVANCE, LOW_LATENCY_SYNTHESIS_ADVANCE
    stock = EngineConfig(chunk_ms=8, buffer_ms=0, denoise=True, low_latency_denoise=True)
    low = replace(stock, noise_model="low_latency")
    assert (stock.synthesis_advance, synthesis_advance("standard", True)) == (FAST_SYNTHESIS_ADVANCE, 0)
    assert (low.synthesis_advance, synthesis_advance("low_latency", True)) == (LOW_LATENCY_SYNTHESIS_ADVANCE, FAST_ADVANCE)
    for disabled in (replace(low, denoise=False), replace(low, low_latency_denoise=False),
                     replace(low, buffer_ms=8), replace(low, chunk_ms=16)):
        assert disabled.synthesis_advance == 0 and not disabled.use_low_latency_denoise
