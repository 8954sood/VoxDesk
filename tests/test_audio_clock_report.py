from scripts.summarize_audio_clock import windows


def reading(n, *, interval=1., stream=5):
    return dict(state="running", stream_id=stream, provider="cpu", interval_s=interval,
                captured_samples=n*48000, requested_samples=n*48002, output_queue_samples=700-n,
                clock_correction_ppm=n-10, starved_samples=n//10,
                delta=dict(captured_samples=48000, requested_samples=48002))


def test_full_window_and_remainder_share_only_the_boundary():
    first, tail = windows(reading(n) for n in range(66))
    assert first["complete"] and first["seconds"] == 60
    assert (first["captured_hz"], first["requested_hz"]) == (48000, 48002)
    assert first["queue_frames_per_second"] == -1
    assert first["correction_ppm_range"] == [-10, 50]
    assert first["delta"]["starved_samples"] == 6
    assert not tail["complete"] and tail["seconds"] == 5


def test_never_bridge_log_gaps_debug_toggles_or_restarts():
    rows = [reading(0), reading(1), reading(4), reading(5), reading(6, interval=None),
            reading(7), {"state": "running", "stream_id": 5}, reading(10), reading(11),
            reading(0, stream=8), reading(1, stream=8)]
    report = list(windows(rows))
    assert [w["stream_id"] for w in report] == [5, 5, 5, 5, 8]
    assert all(w["delta"]["captured_samples"] == 48000 for w in report)
