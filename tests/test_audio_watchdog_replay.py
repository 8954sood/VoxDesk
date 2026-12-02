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

    def test_delayed_ipc_recovers_without_spurious_endpoint_failure(self):
        rows = [message(0, {"state": "running"}),
                message(0, {"progress": {"output": 1, "model": 1}}),
                message(1000, {"progress": {"output": 2, "model": 2}}, delay_ms=3000), message(4000, {"state": "running"}),
                {"end_ns": 5_000_000_000}]
        self.assertIsNone(replay(rows))

    def test_total_ipc_loss_and_backpressure_have_distinct_causes(self):
        rows = [message(0, {"state": "running"})]
        for k in range(8):
            rows.append(message(500*k, {"progress": {"model": 1, "output": 1,
                                                     "denoise": k, "capture": k}}))
        result = replay([*rows, {"end_ns": 3_500_000_000}])
        self.assertEqual(result["fault_code"], 21)
        result = replay([*rows[:2], {"end_ns": 5_000_000_000}])
        self.assertEqual(result["fault_code"], 1)
        self.assertIn("IPC", result["reason"])

    def test_missing_progress_stream_is_distinct_from_missing_status(self):
        rows = [message(0, {"state": "running"})]
        rows.extend(message(k*500, {"state": "running"}) for k in range(1, 12))
        reason = replay([*rows, {"end_ns": 6_000_000_000}])
        self.assertEqual(reason["fault_code"], 1)
        self.assertIn("진행 상태 메시지", reason["reason"])
        rows = [message(0, {"state": "running"})]
        rows.extend(message(k*500, {"progress": {"capture": k, "output": k,
                                                  "model": k, "denoise": k}}) for k in range(12))
        reason = replay([*rows, {"end_ns": 6_000_000_000}])
        self.assertEqual(reason["fault_code"], 1)
        self.assertIn("처리 상태 메시지", reason["reason"])

    def test_incomplete_stage_reports_cannot_blame_directml(self):
        rows = [message(0, {"state": "running"})]
        rows.extend(message(k*500, {"progress": {"model": 1}}) for k in range(8))
        reason = replay([*rows, {"end_ns": 3_500_000_000}])
        self.assertEqual(reason["fault_code"], 1)

    def test_messages_still_in_transit_at_end_do_not_extend_session(self):
        rows = [message(0, {"state": "running"}, delay_ms=30_000), {"end_ns": 10_000_000_000}]
        self.assertIsNone(replay(rows))

    def test_missing_end_record_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "missing end_ns"):
            replay([message(0, {"state": "running"})])


    def test_delayed_burst_cannot_refresh_session_or_overwrite_newer_counts(self):
        from voxdesk.watchdog import sample_time
        rows = [message(0, {"state": "running","sampled_at": 0.}),
                message(0, {"progress":{"capture": 0},"sampled_at": 0.}),
                message(100, {"state":"running","sampled_at": .1}, delay_ms=3900),
                message(200, {"progress":{"capture": 1},"sampled_at": .2}, delay_ms=3800),
                {"end_ns":5_000_000_000}]
        assert replay(rows)["reason"] == "Rust IPC 응답 시간 초과"
        last = {}
        assert sample_time({"progress": {}, "sampled_at": 2.},2.1,last) == 2.
        assert sample_time({"progress": {}, "sampled_at": 1.9},2.2,last) is None
