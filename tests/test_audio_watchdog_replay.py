import unittest

from scripts.replay_audio_watchdog import replay


def message(sent_ms, payload, delay_ms=0):
    return {
        "sent_ns": sent_ms * 1_000_000,
        "ns": (sent_ms + delay_ms) * 1_000_000,
        "message": payload,
    }


class AudioWatchdogReplayTests(unittest.TestCase):
    def test_progress_at_poll_boundary_is_visible_to_watchdog(self):
        rows = [message(0, {"state": "running"}), message(0, {"progress": {"output": 1}}),
                message(3000, {"progress": {"output": 2}}), {"end_ns": 3_000_000_000}]
        self.assertIsNone(replay(rows))

    def test_missing_status_and_progress_reproduces_first_stage_failure(self):
        rows = [message(0, {"state": "running"}),
                message(0, {"progress": {"output": 1, "model": 1}}),
                message(1000, {"progress": {"output": 2, "model": 2}}, delay_ms=3000),
                {"end_ns": 5_000_000_000}]
        result = replay(rows)
        self.assertEqual((result["at_ms"], result["fault_code"]), (3000, 21))

    def test_messages_still_in_transit_at_end_do_not_extend_session(self):
        rows = [message(0, {"state": "running"}, delay_ms=30_000), {"end_ns": 10_000_000_000}]
        self.assertIsNone(replay(rows))

    def test_missing_end_record_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "missing end_ns"):
            replay([message(0, {"state": "running"})])
