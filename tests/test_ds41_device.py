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

    def test_no_alignment_barrier(self):
        with self.assertRaisesRegex(ValueError, "barrier"):
            reduce_rank([task(20, 20, "MatMul")], 1)
