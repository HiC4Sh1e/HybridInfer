import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmarks.ds41_compare_report import summarize


class Comparison(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name)/"rank.jsonl"
        self.rows = [dict(event="prefix", backend="tp8", length=6144, full_input="prompt")]
        for rep in range(4):
            t = 6 if rep else 60
            self.rows.append(dict(event="request", backend="tp8", mode="tp8", length=6144,
                                  phase="measure" if rep else "warmup", rep=rep, ttft_ms=1, hits=6016,
                                  ok=True, output_digest="digest", tpot_ms=t/3, elapsed_ms=1+21*t,
                                  speculative_decoding=dict(draft_tokens=105, accepted_tokens=42),
                                  packets=[[1, 1]]+[[1+i*t, 3] for i in range(1, 22)],
                                  allocated_peak_mib=100, reserved_peak_mib=120, used_mib=200))

    def read_log(self):
        self.log.write_text("".join(json.dumps(row)+"\n" for row in self.rows), encoding="utf8")
        return summarize([self.log])

    def test_excludes_warmup_and_preserves_same_packet_zeroes(self):
        row, = self.read_log()
        self.assertEqual((row["tpot_ms"], row["decode_tps"], row["itl_p50_ms"], row["itl_p95_ms"]),
                         (2., 500., 0., 6.))
        self.assertEqual((row["acceptance"], row["tokens_per_packet"], row["speedup_vs_tp8"]), (.4, 3., 1.))

    def test_rejects_mixed_or_incomplete_evidence(self):
        for key, value in (("ok", False), ("hits", 0), ("rep", 2), ("output_digest", "bad"), ("packets", [[0, 1]])):
            previous = self.rows[-1][key]
            self.rows[-1][key] = value
            with self.assertRaises(ValueError):
                self.read_log()
            self.rows[-1][key] = previous
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.read_log()

    def test_graph_evidence_requires_actual_replays(self):
        for row in self.rows:
            row.update(backend="direct")
            if row["event"] == "request":
                row.update(mode="dspark_graph",
                           graph={k: dict(captures=1, replays=(1+row["rep"])*21, eager=0)
                                  for k in ("draft", "target")})
        self.assertEqual(self.read_log()[0]["mode"], "dspark_graph")
        self.rows[-1]["graph"]["draft"]["replays"] = 63
        with self.assertRaisesRegex(ValueError, "no new replay"):
            self.read_log()
