import copy
import gzip
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch
import sys

import torch

from benchmarks.ds41_step_screen import validated_pairs
from hybridinfer.backends.vllm_ascend.rank import RankTarget, create
from hybridinfer.backends.vllm_ascend.steps import StepGraphs, finish_tail


class Steps(TestCase):
    def test_requires_draft_and_strict_bool(self):
        with self.assertRaisesRegex(ValueError, "requires dspark"):
            create({"step_graphs": True})
        with self.assertRaisesRegex(ValueError, "booleans"):
            create({"step_graphs": 1})

    def test_train_of_calls_uses_current_positions_and_slot_rows(self):
        target = RankTarget(NS(token_lookback_depth=3), None, None, None,
                            NS(device="cpu", capacity=2048), Mock(noise=117))
        target.set_step_graphs(True)
        steps = target.steps
        self.assertIsInstance(steps, StepGraphs)
        ops = steps.graphs
        target._execute = Mock(return_value=(torch.arange(6), 1, 2, 3))
        steps.graphs = {name: op.operation for name, op in ops.items()}
        ids = torch.arange(6).int()
        history = torch.tensor([[2, 1, 0]])
        for start in (512, 515):
            pos = torch.arange(start, start+6)
            slots = torch.stack((pos+11, pos+25))
            self.assertEqual(target.forward("verify", ids, pos, history, start, slots, 6), list(range(6)))
            args, kw = target._execute.call_args
            self.assertEqual(args[4], 2048)
            self.assertEqual(args[5].stride(), (16, 1))
            self.assertTrue(torch.equal(slots, args[5]))
            self.assertEqual(kw["graph_query"].tolist(), [0, 6])
            target.draft.stage.assert_called_with((None, [1, 2, 3]), pos, slots)
        target._execute.reset_mock()
        target.forward("verify", ids, pos, history, 511, slots, 6)
        self.assertEqual(target._execute.call_args.args[4], 517)
        target.set_step_graphs(False)
        target.forward("verify", ids, pos, history, 515, slots, 6)
        self.assertEqual(target._execute.call_args.args[4], 521)
        target.set_step_graphs(True)
        self.assertIs(steps, target.steps)

    def test_joint_round_rereads_page_table_and_stages_only_verified_inputs(self):
        from hybridinfer.backends.vllm_ascend.pages import Pages, Group
        pages = Pages([Group(64, 20), Group(64, 1, True)], 24, 1280, "cpu", Mock())
        rank = RankTarget(NS(token_lookback_depth=3), None, None, None, pages, Mock(noise=100),
                          round_graph=True)
        rank.steps.graphs["round"] = rank.steps._round

        def execute(phase, ids, pos, history, bound, slots, n, *, graph_query):
            self.assertEqual(graph_query.tolist(), [0, n])
            self.assertEqual(bound, 1280)
            self.assertTrue((slots[1] == -1).all())
            self.assertEqual(slots.stride(), (16, 1))
            if phase == "draft":
                self.assertEqual(ids.tolist(), [9]+[100]*4)
                return (torch.arange(10, 15).int(),)
            self.assertEqual(history.tolist(), [[8, 7, 6]])
            return ids+1, ids, ids, ids

        rank._execute = execute
        with pages.reserve(600):
            pages.commit(0, 573)
            ds, pred = rank.round_forward(9, 573, [8, 7, 6])
            self.assertEqual((ds, pred), (list(range(10, 15)), list(range(10, 16))))
            _, pos, slots = rank.draft.stage.call_args.args
            self.assertEqual(pos.tolist(), list(range(573, 579)))
            self.assertEqual(slots[0].tolist(), list(range(637, 643)))
            pages.tables[0][0, 9] = 12
            pages.commit(573, 3)
            ds, pred = rank.round_forward(9, 576, [8, 7, 6], overrides=[-1, 42, -1, -1, -1])
            self.assertEqual((ds[1], pred[2]), (42, 43))
            self.assertEqual(rank.draft.stage.call_args.args[-1][0, 0], 12*64)
            with self.assertRaises(ValueError):
                rank.round_forward(9, 573, [8, 7, 6])

    def test_deferred_outputs_resolved_only_for_matching_pointer(self):
        hidden = torch.zeros((6, 1))
        aux = [hidden]*3
        registry = {hidden.data_ptr(): (1, 2, 3, 4, 5, 6, aux)}
        model = NS(model=NS(norm=lambda x: x*2, _deferred_tail_lmhead_by_ptr=registry))
        model = NS(language_model=model)
        other = hidden.clone()
        self.assertIs(finish_tail(model, (other, aux))[0], other)
        collapse = Mock(return_value=(hidden+1, [hidden+i for i in range(3)]))
        with patch.dict(sys.modules, {"dsv41_kernels.spec_decode": NS(collapse_with_aux=collapse),
                                     "vllm_ascend.ops.triton.triton_utils": NS(get_vectorcore_num=lambda: 64)}):
            out, staged = finish_tail(model, (hidden, aux))
            self.assertEqual(out.mean(), 2)
            self.assertEqual(staged[-1].mean(), 2)
            self.assertFalse(registry)
            collapse.assert_called_once_with(1, 2, 3, 4, 5, 6, vector_cores=64)


class PairEvidence(TestCase):
    def setUp(self):
        # Use real packet timing as a fixture. The synthetic pair order and
        # replay counters below exercise validation only.
        path = Path(__file__).resolve().parents[1]/"benchmarks/ds41-direct.jsonl.gz"
        rows = [r for r in map(json.loads, gzip.decompress(path.read_bytes()).splitlines())
                if r["backend"] == "direct" and r.get("length", 6144) == 6144]
        prefix = next(r for r in rows if r["event"] == "prefix")
        reject = next(r for r in rows if r["event"] == "controlled_rejections")
        self.reference = {6144: (prefix["full_input"], reject["output_digest"])}
        self.rows = [rows[0], prefix]
        count = 0
        for r in [r for r in rows if r.get("mode") == "dspark_graph"]:
            for candidate in ((1, 0) if r["rep"] == 2 else (0, 1)):
                sample = copy.deepcopy(r)
                if candidate:
                    sample["mode"] = "dspark_step_graph"
                    count += len(sample["speculative_decoding"]["rounds"])
                for key in ("draft_step", "verify_step"):
                    sample["graph"][key] = dict(captures=1, replays=count, eager=0)
                self.rows.append(sample)
        self.rows.extend([reject, rows[-1]])

    def test_validates_order_rollback_replays_and_itl(self):
        pairs = validated_pairs(self.rows, [6144], 3, self.reference)
        self.assertEqual([a["order"] for a, _ in pairs], [0, 1, 0])
        for mutate in ("order", "rollback", "itl", "counter", "completed"):
            bad = copy.deepcopy(self.rows)
            if mutate == "order":
                bad[6:8] = bad[6:8][::-1]
            elif mutate == "rollback":
                bad[-2]["rounds"][0][1] = 5
            elif mutate == "itl":
                bad[-3]["itl_p95_ms"] += 1
            elif mutate == "counter":
                bad[-3]["graph"]["draft_step"]["replays"] -= 1
            else:
                bad.pop()
            with self.assertRaises(ValueError):
                validated_pairs(bad, [6144], 3, self.reference)
