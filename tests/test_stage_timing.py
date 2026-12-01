import pytest

from scripts.stage_timing import StageTiming


def test_marker_at_read_boundary_joins_its_own_output_callback():
    trace = StageTiming()
    rate = 48000
    # Input sample 4800 corresponds to generated sample 4862 after both causal FIRs.
    # The model needs DF output through sample 5256, released at source boundary 5760.
    trace.hops = [dict(end=5040, fir=62, trigger=5760, required=1752, df_delay=216,
                       dequeued=.1201, df_start=.1202, df_end=.1212, down_end=.1213,
                       ort_start=.1214, ort_end=.1254, synth_start=.12541, synth_end=.12542,
                       queued=.126, up_ms=.02, ahead=240)]
    trace.callbacks = [.125, .130, .135]
    trace.reads = [(0, 4862, .130), (4862, 5040, .135)]
    starts = list(range(0, 6240, 480))
    marker = dict(source_sample=4800, clip="tone", valid=True, reader_callback_ms=50.,
                  stages={"input_to_render_ms": 35.})
    row = trace.report([marker], starts, [p/rate for p in starts], 6240)["markers"][0]
    assert row["internal_ms"] == pytest.approx(35.)
    assert sum(row["ms"].values()) == pytest.approx(35.)
    assert row["ms"]["df10_vox8_alignment"] == pytest.approx(6.)
    assert row["ms"]["voxlock_right_context"] == pytest.approx(4.5)
    assert row["ms"]["wait_next_render"] == pytest.approx(4.)
    assert row["ms"]["later_render_callbacks"] == pytest.approx(5.)
    assert row["first_capture_ms"] == pytest.approx(10.)
    assert row["subsequent_capture_ms"] == pytest.approx(10.)
