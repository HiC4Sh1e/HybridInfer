from unittest import TestCase

from benchmarks.ds41_device import reduce_rank


def task(t, d, op, stream="2"):
    return {"Task Start Time(us)": str(t), "Task Duration(us)": str(d), "OP Type": op,
            "Stream ID": stream, "Task Type": "COMMUNICATION" if op.startswith("hcom") else "AI_CORE"}


class DeviceTimeline(TestCase):
    def test_non_overlapping_wall_time_and_deduplication(self):
        rows = [task(0, 1, "OnesLike"), task(2, 7, "hcom_allReduce_"),
                task(2, 7, "hcom_allReduce_", "N/A"), task(20, 20, "X"), task(23, 20, "Y"),
                task(50, 2, "hcom_broadcast_"), task(50, 2, "hcom_broadcast_", "N/A")]
        out = reduce_rank(reversed(rows), 2)
        self.assertEqual(out["span_us"], 16)
        self.assertEqual(out["busy_us"], 12.5)
        self.assertEqual(out["op_us"], {"X": 10, "Y": 10, "hcom_broadcast_": 1})
        self.assertEqual(out["gap_before_us"], {"hcom_broadcast_": 3.5})

    def test_native_barrier_excludes_overlapping_launch(self):
        rows = [task(0, 1, "OnesLike"), task(2, 7, "hcom_allReduce_AicpuKernel", "N/A"),
                task(3, 2, "HcclLaunchAicpuKernel"), task(11, 3, "_Z3fooiii")]
        out = reduce_rank(rows, 1)
        self.assertEqual(out["span_us"], 3)
        self.assertEqual(out["op_us"], {"foo": 3})

    def test_steady_intervals_clip_crossing_work_and_keep_idle_time(self):
        op = "dsv41_mix_t6_aux_greedy_aic32_v1_kernel"
        rows = [task(1, 3, "hcom_allReduce_"), task(5,10,"prior"), task(10,3,op),
                task(24,2,op), task(28,10,"next"), task(32,3,op)]
        stats = reduce_rank(rows, 3, steady=True)
        self.assertEqual(stats["intervals_us"], [14,8])
        self.assertEqual(stats["steady_calls"][op], 1)
        self.assertEqual(stats["steady_op_us"]["prior"], 2.5)
        self.assertEqual(stats["steady_op_us"]["next"], 2)
        self.assertEqual(stats["steady_busy_us"], 5.5)
        self.assertEqual(stats["steady_gap_us"], 5.5)
        with self.assertRaisesRegex(ValueError, "T6 MIX"):
            reduce_rank(rows, 4, steady=True)

    def test_profile_window_starts_after_first_token_and_stops_at_last_verify(self):
        from benchmarks.ds41_stock_device import Window
        from unittest.mock import Mock
        from types import SimpleNamespace as NS

        calls = []
        runner = NS(sample=lambda hidden,batch,grammar: calls.append(batch.num_tokens))
        original = runner.sample
        capture = Mock()
        capture.start.side_effect = lambda: calls.append("start")
        capture.stop.side_effect = lambda: calls.append("stop")
        hook = Window(runner, capture, lambda: calls.append("sync"))
        for n in [128]+[6]*11:
            runner.sample(None, NS(num_tokens=n), None)
        self.assertEqual(hook.finish(), [128]+[6]*11)
        self.assertIs(runner.sample, original)
        self.assertEqual(calls, [128, "start", "sync"]+[6]*11+["stop"])
        with self.assertRaisesRegex(RuntimeError, "unexpected prefill"):
            hook = Window(runner, capture, lambda: None)
            try:
                runner.sample(None, NS(num_tokens=119), None)
            finally:
                hook.finish()
        self.assertIs(runner.sample, original)

    def test_async_speculative_call_after_last_delivery_is_outside_capture(self):
        from benchmarks.ds41_stock_device import Window
        from types import SimpleNamespace as NS
        from unittest.mock import Mock

        worker, capture = NS(sample=Mock()), Mock()
        window = Window(worker, capture, Mock())
        for count in [128]+[6]*171:
            worker.sample(None, NS(num_tokens=count), None)
        capture.stop.assert_called_once()
        worker.sample(None, NS(num_tokens=6), None)
        self.assertEqual(window.finish(), [128]+[6]*172)
        capture.stop.assert_called_once()

    def test_no_alignment_barrier(self):
        with self.assertRaisesRegex(ValueError, "barrier"):
            reduce_rank([task(20, 20, "MatMul")], 1)
