from copy import deepcopy
from importlib.util import find_spec
from unittest import TestCase, skipUnless

from benchmarks.ds41_tpot41_update import (ROOT, default_report, delta, order_report, paired_report,
                                            read, select, summarize)


class Evidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = read(ROOT/"ds41-four-stock.jsonl.gz")
        cls.optimized = read(ROOT/"ds41-four-optimized.jsonl.gz")

    def test_default_audit_is_not_a_benchmark(self):
        data = read(ROOT/"ds41-default-audit.jsonl.gz")
        reference = read(ROOT/"ds41-five-stock.jsonl.gz")
        audit = default_report(data, reference)
        self.assertEqual([c["repeat_ok"] for c in audit if c["suffix"] == 128], [False]*4)
        self.assertFalse(any(c["same_as_native"] for c in audit if c["mode"] != "native"))
        data[4]["hits"] = 0
        with self.assertRaisesRegex(ValueError, "invalid default audit"):
            default_report(data, reference)

    def test_order_report_excludes_diverged_drafts(self):
        data = read(ROOT/"ds41-order-optimized.jsonl.gz")
        result = order_report(data)
        self.assertEqual(result["checked_indices"], 728*8*8*6*512)
        self.assertEqual(result["counts"]["repeat"]["compared"], 24)
        self.assertEqual(len(result["no_common_rounds"]), 2)
        with self.assertRaisesRegex(ValueError, "matrix"):
            order_report(data[:1]+data[2:])
        data[1]["comparisons"]["first"]["max_different_ids"]["8"] = 1
        with self.assertRaisesRegex(ValueError, "aligned inputs"):
            order_report(data)

    def test_legacy_controls(self):
        s = summarize(self.stock, "tp8", None, self.stock)
        o = summarize(self.optimized, "ascend950", None, self.stock)
        self.assertEqual(len(delta(s, o)), 5)
        self.assertTrue(all(len(r["samples_ms"]) == 5 for r in s["rows"]))
        self.assertTrue(all(r["first_difference"] is None for r in o["probes_vs_old_stock"]))

    def test_switches_and_evidence(self):
        sample = deepcopy(self.optimized)
        sample[0].update(tpot41_profile="five_rows", capacity=524288, row_split=True,
                         target_40l=True, draft_chain=True, verifier_seed=True, draft_tail_input=True)
        def audit(rows):
            return summarize(rows, "ascend950", "five_rows", self.stock)
        audit(sample)
        for event, key, wrong in (("prefix", "full_input", "bad"), ("request", "hits", 6015),
                                  ("request", "ok", False), ("request", "rep", 2),
                                  ("loaded", "row_split", False), ("loaded", "verifier_seed", False),
                                  ("prompt_probe", "input_digest", "bad")):
            bad = deepcopy(sample)
            select(bad, event)[0][key] = wrong
            with self.assertRaises(ValueError):
                audit(bad)
        with self.assertRaises(ValueError):
            audit(sample[:-1])

    def test_detect_different_token_and_ignore_warmup(self):
        trial = deepcopy(self.stock)
        p = select(trial, "prompt_probe")[0]
        p["prefix_digests"][4] = "different"
        p["prefix_digests"][-1] = p["output_digest"] = "changed"
        select(trial, "request")[0]["elapsed_ms"] += 1000
        a = summarize(trial, "tp8", None, self.stock)
        b = summarize(self.stock, "tp8", None, self.stock)
        self.assertEqual(a["probes_vs_old_stock"][0]["first_difference"], 5)
        self.assertEqual(a["rows"], b["rows"])

    @skipUnless(find_spec("hybridrsi"), "HybridRSI is an optional offline dependency")
    def test_strict_paired_screen(self):
        log = [dict(event="loaded", modes=["local", "rows"], ranks=8, repeats=5, capacity=524288)]
        for prefix in select(self.stock, "prefix"):
            n = prefix["length"]
            requests = [r for r in select(self.stock, "request") if r["length"] == n]
            info = dict(length=n, backend="ascend950")
            expected = requests[0]["output_digest"]
            log.append(dict(event="prefix", full_input=prefix["full_input"], expected=expected, **info))
            for rep, request in enumerate(requests):
                order = ("rows", "local") if rep and rep % 2 == 0 else ("local", "rows")
                for mode in order:
                    log.append(dict(request, backend="ascend950", mode=mode))
            log.append(dict(event="indices", ranks=8, rounds=11, ids_per_layer_per_rank=11*6*512,
                            packet_differences=0, max_different_ids=dict.fromkeys(
                                ("2", "8", "14", "20", "24", "28", "32", "36"), 0), **info))
            for size in (119, 93):
                log.append(dict(event="probe", suffix=size, ok=True, rounds_equal=True,
                                outputs=["a", "a"], **info))
        log.append(dict(event="completed"))
        result = paired_report(log, self.stock)
        self.assertTrue(result["consistent"])
        self.assertFalse(result["screen_passed"])
        select(log, "indices")[1]["max_different_ids"]["2"] = 1
        self.assertFalse(paired_report(log, self.stock)["consistent"])
        log[2], log[3] = log[3], log[2]
        with self.assertRaisesRegex(ValueError, "execution order"):
            paired_report(log, self.stock)
