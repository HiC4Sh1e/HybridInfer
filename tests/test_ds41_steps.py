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
from hybridinfer.backends.vllm_ascend.ascend950.rank import RankTarget, create
from hybridinfer.backends.vllm_ascend.ascend950.steps import StepGraphs, finish_tail


class Steps(TestCase):
    def test_inline_round_copy_uses_one_submission_and_detached_tokens(self):
        from hybridinfer.backends.vllm_ascend.ascend950.steps import TokenExchange
        exchange = TokenExchange(Mock())
        stream = Mock(npu_stream=7)
        src, dst = torch.empty(10, dtype=torch.int32), torch.empty(11, dtype=torch.int32)
        exchange.host = src, src.numpy(), dst
        graph_input, output = torch.zeros_like(src), torch.arange(11, dtype=torch.int32)
        graph = Mock()
        entry = NS(inputs=(graph_input,), outputs=(output,), graph=graph)
        exchange.entries[exchange._key(None, "cpu", stream, (src,))] = entry
        with patch.object(torch, "npu", NS(current_stream=lambda _:stream), create=True):
            first = exchange.exchange([2]*10, "cpu")
            output.add_(9)
            self.assertEqual(exchange.exchange([5]*10, "cpu"), list(range(9,20)))
            self.assertEqual(first, list(range(11)))
            self.assertEqual(graph_input.tolist(), [5]*10)
            self.assertEqual(graph.replay.call_count, 2)
            self.assertEqual(stream.synchronize.call_count, 2)
            self.assertEqual(exchange.replays, 2)
            entry.outputs = (torch.zeros(10),)
            with self.assertRaisesRegex(RuntimeError, "proposals"):
                exchange.exchange([5]*10, "cpu")

    def test_paired_engram_reuses_stock_graph_buffers_not_history(self):
        for key in ("paired_engram", "pinned_round"):
            with self.assertRaisesRegex(ValueError, "requires dspark"):
                create({key:True})
        rank = RankTarget(NS(token_lookback_depth=3), None, None, None, NS(device="cpu"), Mock(noise=42))
        with self.assertRaisesRegex(ValueError, "two-table"):
            rank.bind_paired_engram(None)
        runtime = Mock(graph_inputs={"engram_query_start_loc":torch.ones(2),
                                     "engram_valid_token_count":torch.zeros(1)})

        def project(model, mode, args, kwargs):
            self.assertEqual(kwargs.pop("engram_query_start_loc").tolist(), [0,6])
            self.assertEqual(kwargs.pop("engram_valid_token_count").item(), 6)
            h = kwargs["lookback_token_ids"]
            kwargs.update(engram_mask=True, engram_lookups={1:h, 14:h})

        runtime.prepare_before_forward.side_effect = project
        rank.bind_paired_engram(runtime)
        for step in (2,5):
            history = torch.full((1,3), step)
            inputs = rank._paired_inputs(None, None, history, "FULL")
            self.assertIs(inputs["engram_lookups"][14], history)
        rank.set_step_graphs(False, joint=True)
        with self.assertRaisesRegex(ValueError, "before capturing"):
            rank.bind_paired_engram(runtime)

    def test_requires_draft_and_strict_bool(self):
        with self.assertRaisesRegex(ValueError, "requires dspark"):
            create({"step_graphs": True})
        with self.assertRaisesRegex(ValueError, "booleans"):
            create({"step_graphs": 1})

    def test_sharded_head_uses_distinct_graph_and_requires_joint_replay(self):
        with self.assertRaisesRegex(ValueError, "requires round_graph"):
            create({"sharded_heads": True, "dspark": True})
        pages = NS(device="cpu", committed=550, end=560, max_step=6)
        rank = RankTarget(NS(token_lookback_depth=2), None, None, None, pages, Mock(noise=42),
                          round_graph=True, sharded_heads=True)
        for name, first in (("round", 10), ("round_heads", 20)):
            rank.steps.graphs[name] = Mock(return_value=(torch.arange(first, first+11), 1, 2, 3, 4, 5))
        for heads in (True, False, True):
            rank.set_step_graphs(False, joint=True, context=True, heads=heads)
            drafts, target = rank.round_forward(3, 550, [2, 1])
            self.assertEqual(drafts[0], 20 if heads else 10)
            self.assertEqual(target[-1], drafts[0]+10)
        self.assertEqual(rank.steps.graphs["round_heads"].call_count, 2)
        self.assertEqual(rank.steps.graphs["round"].call_count, 1)

    def test_mixed_heads_consume_handoff_and_restore_draft_state(self):
        from hybridinfer.backends.vllm_ascend.ascend950 import heads
        draft = Mock(model=NS(_defer_tail_lmhead=False, _pending_tail_lmhead=object()))
        draft.side_effect = RuntimeError("failed forward")
        with self.assertRaisesRegex(RuntimeError,"failed forward"):
            heads.draft_forward(draft, torch.arange(5), torch.arange(5))
        self.assertFalse(draft.model._defer_tail_lmhead)
        self.assertIsNone(draft.model._pending_tail_lmhead)
        hidden = torch.zeros((6, 1))
        aux = [torch.tensor([i]) for i in range(3)]
        pending = (1, 2, 3, 4, 5, [6, 7, 8], aux)
        registry = {hidden.data_ptr():pending}
        owner = NS(model=NS(_deferred_tail_lmhead_by_ptr=registry))
        ctx = Mock()
        ctx.all_gather_dim.return_value = torch.zeros((8, 96))
        with patch.object(heads, "_window", return_value=ctx), patch.object(
                heads, "_mix", return_value=(None, hidden, aux)) as mix:
            pred, *states = heads.verify(owner, (hidden, []))
        self.assertEqual(6, pred.numel())
        self.assertEqual(states, aux)
        self.assertEqual(registry, {})
        mix.assert_called_once_with(owner, pending[:5], greedy=True, inputs=pending[5], outputs=aux)

    def test_vocab_pairs_choose_lowest_rank_then_tile_in_ties(self):
        from hybridinfer.backends.vllm_ascend.ascend950.heads import winners
        pairs = torch.zeros((8, 6, 8, 2), dtype=torch.float32)
        pairs[:, :, :, 1] = torch.arange(8)*2048
        pairs[7, :, 7] = torch.tensor([2., 16159.])
        pairs[3, 1, 2] = torch.tensor([2., 4211.])
        pairs[3, 1, 6] = torch.tensor([2., 12551.])
        pairs[0, 2, 0] = torch.tensor([3., 0.])
        result = winners(pairs.view(8, 96))
        self.assertEqual(result.dtype, torch.int32)
        self.assertEqual(result.tolist(), [129279, 3*16160+4211, 0, 129279, 129279, 129279])

    def test_context_replay_only_after_six_committed_rows(self):
        from hybridinfer.backends.vllm_ascend.ascend950.dspark import Draft
        with self.assertRaisesRegex(ValueError, "requires round_graph"):
            create({"context_graph": True})
        d = Draft(Mock(), 123, set(), [])
        d.rows = [0, 1, 2]
        aux = [torch.arange(6).view(6, 1)]*3
        positions, slots = torch.arange(6), torch.arange(18).view(3, 6)
        graph = Mock()
        for committed in range(1, 7):
            d.stage((None, aux), positions, slots)
            d.commit(committed, full_graph=graph)
            self.assertIsNone(d.pending)
            if committed < 6:
                graph.assert_not_called()
                _, pos, mapped = d.model.precompute_and_store_context_kv.call_args.args
                self.assertEqual(pos.numel(), committed)
                self.assertEqual(mapped[0].tolist(), list(range(committed)))
        graph.assert_called_once_with(positions, slots, *aux)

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
        from hybridinfer.backends.vllm_ascend.ascend950.pages import Pages, Group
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

    def test_inline_staging_does_not_publish_the_rejected_suffix(self):
        from hybridinfer.backends.vllm_ascend.ascend950.pages import Pages, Group
        for bad in (dict(round_graph=False), dict(round_graph=True, context_graph=True)):
            with self.assertRaisesRegex(ValueError, "inline_context"):
                create(dict(dspark=True, inline_context=True, **bad))
        pages = Pages([Group(64, 20)], 24, 1280, "cpu", Mock())
        rank = RankTarget(NS(token_lookback_depth=2), None, None, None, pages, Mock(noise=100),
                          round_graph=True, inline_context=True)
        steps = rank.steps
        rank.store_candidates = Mock()
        rank._execute = Mock(side_effect=[(torch.arange(5).int(),), (torch.arange(6).int(), 1, 2, 3)]*2)
        steps.graphs["inline"] = steps._round
        with pages.reserve(580):
            pages.commit(0, 573)
            rank.round_forward(9, 573, [8, 7])
            self.assertEqual(pages.committed, 573)
            pos, slots, *aux = rank.store_candidates.call_args.args
            self.assertEqual(aux, [1, 2, 3])
            self.assertEqual(pos.tolist(), list(range(573, 579)))
            pages.commit(573, 1)
            rank.commit_context(1)
            rank.draft.commit.assert_not_called()
            rank.round_forward(4, 574, [9, 8])
            new = rank.store_candidates.call_args.args[1]
            self.assertEqual(new[0, :5].tolist(), slots[0, 1:].tolist())
            pages.commit(574, 3)
            with self.assertRaisesRegex(ValueError, "frontier"):
                rank.commit_context(4)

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
        path = Path(__file__).resolve().parents[1]/"benchmarks/data/ds41-direct.jsonl.gz"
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

    def test_archived_probe_separates_optimization_parity_from_greedy_parity(self):
        from benchmarks.ds41_step_screen import diagnostics, read
        from benchmarks.ds41_compare_report import summarize
        path = Path(__file__).resolve().parents[1]/"benchmarks/data/ds41-round.jsonl.gz"
        ref = {r["length"]: (None, r["output_digest"]) for r in read(path) if r["event"] == "request"}
        evidence = diagnostics(path, summarize([path], 5), ref)
        self.assertEqual(len(evidence["timings"]), 12)
        self.assertFalse(evidence["all_greedy_equal"])
        self.assertTrue(all(p["control_equal"] for p in evidence["probes"]))

    def test_context_evidence_requires_replay_only_for_full_commits(self):
        from benchmarks.ds41_step_screen import read
        path = Path(__file__).resolve().parents[1]/"benchmarks/data/ds41-context.jsonl.gz"
        rows = read(path)
        lengths = [r["length"] for r in rows if r["event"] == "prefix"]
        prompts = {r["length"]: r["full_input"] for r in rows if r["event"] == "prefix"}
        ref = {r["length"]: (prompts[r["length"]], r["output_digest"])
               for r in rows if r["event"] == "request"}
        self.assertEqual(len(validated_pairs(rows, lengths, 5, ref)), 5)
        first = next(r for r in rows if r.get("mode") == "dspark_context_graph" and r["rep"] == 1)
        first["graph"]["context"]["replays"] += 1
        with self.assertRaisesRegex(ValueError, "intended arm"):
            validated_pairs(rows, lengths, 5, ref)

    def test_ordinary_reconstruction_is_diagnostic_only(self):
        from benchmarks.ds41_step_screen import read
        path = Path(__file__).resolve().parents[1]/"benchmarks/data/ds41-moe-probe.probes.jsonl.gz"
        first, second = read(path)
        self.assertFalse(first["greedy_equal"])
        self.assertTrue(second["greedy_equal"])
        data = first["diagnostic"]["fresh"]
        other = data["ordinary_other"]["worst_rank_max_abs"]
        self.assertEqual(other["1.selection.0"], 0)
        self.assertEqual(other["1.selection.1"], 0)
        self.assertEqual(other["1.mlp.in"], 0)
        self.assertGreater(other["1.routed"], 0)
        self.assertIsNone(data["row_moe_other"]["first_change"])
        self.assertEqual(len(data["row_moe_other"]["checkpoints"]), 40)

    def test_profiles_and_fp4_probes_are_separate_from_steady_state(self):
        stamp = dict(backend="direct", length=6144)
        extra = dict(stamp, event="device_trace", ranks=8, mode="dspark_step_graph",
                     output_digest=self.reference[6144][1])
        self.rows.insert(-2, extra)
        stats = {f"{case}_{n}": [0.]*n for n in range(2, 7)
                 for case in ("interleaved", "same_six", "with_zero")}
        self.rows.insert(-1, dict(stamp, event="local_fp4", max_abs=stats))
        self.assertEqual(len(validated_pairs(self.rows, [6144], 3, self.reference)), 3)
        extra["ranks"] = 1
        with self.assertRaisesRegex(ValueError, "profiler"):
            validated_pairs(self.rows, [6144], 3, self.reference)
        extra["ranks"] = 8
        stats["same_six_6"][-1] = 1e-6
        with self.assertRaisesRegex(ValueError, "FP4"):
            validated_pairs(self.rows, [6144], 3, self.reference)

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
