from types import SimpleNamespace as NS
from unittest.mock import Mock
import unittest

import torch

from benchmarks.ds41_cache_study import conditions, study
from benchmarks.ds41_cache_trace import CacheTrace, bits, describe
from hybridinfer.models.ds41 import digest


class CacheStudy(unittest.TestCase):
    def test_cold_resident_new_return_reset(self):
        worker = Mock()
        worker.reset_prefix_cache.return_value = True
        worker.engine.collective_rpc.return_value = [None, {"decode": []}]
        ids = [5]*7168
        suffixes = [[7]*119, [8]*93]
        entries = []
        hits = [0,7040,0,0,7040,0,0]

        def infer(req):
            group, index = divmod(len(entries), 8)
            tokens = [4]*req["max_new_tokens"]
            return dict(token_ids=tokens, cache_hits=[7040 if index else hits[group]], stats={"speculative_decoding": None})

        def emit(event, **row):
            entries.append(row)

        worker.infer.side_effect = infer
        args = NS(namespaces=2, resets=2, no_trace=False)
        study(worker, args, ids, digest([4]*1024), suffixes, emit)
        self.assertEqual(worker.reset_prefix_cache.call_count, 2)
        self.assertEqual(len(entries), 56)
        self.assertEqual([row["case"] for row in entries[::8]], [c for c, _, _ in conditions(2, 2)])
        self.assertEqual([row["cached_tokens"] for row in entries[::8]], hits)
        self.assertEqual(sum(row["trace"] is not None for row in entries), 28)
        self.assertEqual(len({row["input_digest"] for row in entries}), 3)
        for i, (_, salt, _) in enumerate(conditions(2, 2)):
            self.assertEqual({c.args[0].get("cache_salt") for c in worker.infer.call_args_list[8*i:8*i+8]}, {salt})
        entries.clear()
        hits[2] = 7040
        with self.assertRaisesRegex(RuntimeError, "cache isolation"):
            study(worker, args, ids, digest([4]*1024), suffixes, emit)

    def test_first_mismatch_in_attention_and_clean_probes(self):
        from pathlib import Path
        from benchmarks.ds41_cache_trace import spans
        from benchmarks.ds41_cache_compare import attention_diff, compare
        path = Path(__file__).resolve().parents[1]/"benchmarks"/"data"
        report = compare(path/"ds41-cache-stock.jsonl.gz", path/"ds41-cache-direct.jsonl.gz",
                         path/"ds41-stock-repeat.jsonl.gz")
        self.assertTrue(report["stock_reproduced"])
        study = compare(path/"ds41-cache-attention.jsonl.gz", path/"ds41-layout-direct.jsonl.gz",
                        path/"ds41-stock-repeat.jsonl.gz")
        groups = study["domains"]
        self.assertIsNone(groups["vllm"]["resident"]["vs_initial"]["0"]["attention"])
        first_change = groups["direct"]["initial"]["vs_initial"]["0"]["attention"][0]
        self.assertEqual(first_change, dict(layer=2, start=0, first_changed_chunk={"output":1408}))
        self.assertIsNone(groups["direct"]["alternate"]["answers"][1]["first_difference"])
        self.assertFalse(report["cold_pair_exact"])
        en, cn = report["domains"]["direct"]["initial"]["answers"]
        self.assertEqual([en["first_difference"],cn["first_difference"]],[12,9])
        a = torch.arange(129)
        sample = dict(layer=2,start=2048,count=129,query=spans(a),indices=None,output=spans(a))
        a[-1] += 1
        change, = attention_diff([sample],[dict(sample,output=spans(a))])
        self.assertEqual(change["first_changed_chunk"],dict(output=2176))
        self.assertIsNone(attention_diff([], [sample]))

    def test_profile_uses_clean_stock_and_separates_source_pages_from_slot_permutation(self):
        import json
        from pathlib import Path
        from benchmarks.ds41_cache_compare import source_comparison
        path = Path(__file__).resolve().parents[1]/"benchmarks"/"data"
        report = source_comparison(path/"ds41-profile-stock.jsonl.gz", path/"ds41-source-direct.jsonl.gz",
                                   path/"ds41-stock-repeat.jsonl.gz")
        # Integer request indices become strings in the portable JSON report.
        expected = json.loads((path/"ds41-source-screen.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(json.dumps(report)), expected)
        self.assertTrue(report["after_clean"])
        cases = report["cases"]
        cold = cases["initial"]["vs_stock"][0]
        changed = {k:v for k,v in cold["first_source_page_difference"].items() if v is not None}
        self.assertEqual(changed, {"language_model.model.layers.2.self_attn.long_kv_cache.0":12})
        self.assertEqual(cold["attention"][0], dict(layer=2, start=0, first_changed_chunk={"output":1408}))
        self.assertEqual(cases["producer"]["vs_direct_initial"][0]["attention"], [])
        first = cases["reverse"]["vs_direct_initial"][0]["attention"][0]
        self.assertEqual(first, dict(layer=1, start=0, first_changed_chunk={"output":512}))
        self.assertEqual([a["first_difference"] for a in cases["natural"]["answers"]], [12,9])

    def test_compressed_layer_trace_separates_mapping_from_physical_values(self):
        from benchmarks.ds41_cache_trace import source_pages, mla_metadata
        name = "model.layers.2.self_attn.long_kv_cache"
        cache = NS(kv_cache_groups=[NS(uses_slot_mapping=True, layer_names=[name])], num_blocks=4)
        raw = torch.arange(32, dtype=torch.int32).view(8,4)
        table = torch.tensor([[3,1]])
        pages = source_pages({name:NS(kv_cache=raw)}, cache, table.tolist())
        self.assertEqual(pages[name+".0"], [bits(raw[6:8]),bits(raw[2:4])])
        view = NS(block_table=table, flat_slot_mapping=raw,
                  query_start_loc=raw[0], seq_lens=raw[1], cache_seq_lens=raw[2],
                  a5_smla_plans={2:raw[3]})
        params = mla_metadata(NS(swa=view, attention=view, compressor=NS(cache=view),
                                 indexer=NS(cache=view)),256)
        self.assertEqual(params["cmp_table"]["digest"],bits(table[0]))
        self.assertEqual(params["plan"]["digest"],bits(raw[3]))

    def test_fused_plan_hit_reissues_its_own_jobs(self):
        from hybridinfer.backends.vllm_ascend.ascend950.rank import RoundMetadata, _target_forward
        cache = NS(_plan=None)
        state = NS(_tasks=(), _replay_cache=cache, executor=NS(submission_in_flight=False))
        cache.reset = lambda: setattr(cache, "_plan", None)
        seen = []

        def build(fn, **kw):
            if cache._plan is None:
                cache._plan = NS(metadata=fn())
                state._tasks = (object(), object())
            return cache._plan.metadata

        def begin():
            self.assertTrue(state._tasks)
            seen.append(state._tasks)
            state.executor.submission_in_flight = True

        def finish():
            state._tasks = ()
            state.executor.submission_in_flight = False

        state.run_build, state.begin_forward, state.finish = build, begin, finish
        producer = RoundMetadata(state, True)
        for _ in range(3):
            producer.run_build(dict)
            with _target_forward(producer):
                with self.assertRaisesRegex(RuntimeError, "not retired"):
                    producer.run_build(dict)
        self.assertEqual((producer.builds,producer.reused), (3,2))
        self.assertEqual(seen, [seen[0]]*3)
        cache.reset()
        producer.run_build(dict)
        with self.assertRaisesRegex(RuntimeError, "consumer"):
            with _target_forward(producer):
                raise RuntimeError("consumer")
        self.assertNotEqual(seen[-1],seen[0])
        self.assertFalse(state.executor.submission_in_flight)
        fresh = RoundMetadata(state, False)
        for _ in range(2):
            fresh.run_build(dict)
            with _target_forward(fresh):
                pass
        self.assertNotEqual(seen[-1],seen[-2])
        self.assertEqual(fresh.reused,0)

    def test_valid_index_hash_excludes_padding(self):
        from benchmarks.ds41_cache_trace import index_spans
        idx = torch.tensor([[3,4,5],[5,6,7]])
        length = torch.tensor([1,2])
        checkpoint = index_spans(idx, length)
        idx[:,2] = 12
        self.assertEqual(index_spans(idx,length),checkpoint)
        idx[1,:2] = torch.tensor([6,5])
        perm = index_spans(idx,length)
        self.assertNotEqual(perm["ordered"],checkpoint["ordered"])
        self.assertEqual(perm["sorted"],checkpoint["sorted"])
        with self.assertRaises(ValueError):
            index_spans(idx,torch.tensor([1,4]))

    def test_replay_cold_to_two_probes(self):
        from pathlib import Path
        from benchmarks.ds41_layout import extract, replay, validate, reverse_one_pair
        from hybridinfer.backends.vllm_ascend.ascend950.pages import Group, Pages
        source = Path(__file__).resolve().parents[1]/"benchmarks/data/ds41-cache-stock.jsonl.gz"
        layout = extract(source)
        self.assertEqual(validate(layout, 9279), 424)
        flipped = reverse_one_pair(layout)
        self.assertEqual(validate(flipped, 9279), 424)
        self.assertEqual(layout[0][0]["tables"][2][3:5], [22,23])
        self.assertEqual(flipped[0][0]["tables"][2][3:5], [23,22])
        self.assertEqual(flipped[0][1:], layout[0][1:])
        self.assertEqual(validate(extract(source, "new-0"), 9279), 636)
        with self.assertRaises(ValueError):
            validate(layout, 430)
        bad = extract(source)
        bad[1][0]["tables"][1][0] = 1
        with self.assertRaises(ValueError):
            validate(bad, 9279)
        groups = [Group(128, 128), Group(32, 1, True)] + [Group(128, 128, False, 127)]*11
        pages = Pages(groups, 9279, 16384, "cpu", Mock(), max_step=2048)
        target = NS(pages=pages, round_forward=Mock())
        for offset in (0,437):
            pages.unpin()
            with replay(target,layout,offset=offset):
                for i, calls in enumerate([layout[0]]+[layout[1]]*5+layout[2:]):
                    start = calls[-1]["start"]
                    end = start + (68 if i < 6 else 36)
                    opts = dict(reuse=True) if i else dict(pin=True, cache_tokens=7040, prompt_length=7168)
                    with pages.reserve(end,**opts):
                        for step in calls:
                            a,n=step["start"],step["count"]
                            positions = torch.arange(a, a+n)
                            if n==6:
                                target.round_forward(1,a,[1,2,3])
                                slots = pages.indexed_slots(positions)
                            else:
                                slots = pages.slots(positions,a,n)
                            for j,row in enumerate(step["tables"]):
                                expected = [k+offset if k else 0 for k in row]
                                self.assertEqual(pages.tables[j][0,:len(row)].tolist(),expected)
                                self.assertEqual(slots[j,0].item(),-1 if j == 1 else
                                                 128*expected[a//128]+a%128)
                            pages.commit(a,n)
                        self.assertGreater(pages.tables[0][0,56].item(),0)
                    self.assertEqual(pages.prefix,7040)
            self.assertFalse(pages.live)

    def test_relocation_and_zeroing_only_touch_private_pages(self):
        from benchmarks.ds41_cache_direct import placement
        from hybridinfer.backends.vllm_ascend.ascend950.pages import Group, Pages
        zero = Mock()
        pool = Pages([Group(128, 8), Group(32, 1, True)], 20, 1024, "cpu", zero)
        with placement(pool, 7, True):
            with pool.reserve(370, pin=True, cache_tokens=256, prompt_length=360):
                pool.commit(0, 363)
                self.assertEqual(pool.tables[0][0,:3].tolist(), [8,9,10])
                self.assertEqual(pool.slots(torch.tensor([0]),0,1).tolist(), [[1024],[-1]])
                zero.assert_called_with([0,8,9,10,11])
            with pool.reserve(400, reuse=True):
                self.assertEqual(pool.tables[0][0,:4].tolist(), [8,9,12,13])
                zero.assert_called_with([0,12,13,14])
        pool.unpin()
        with self.assertRaises(ValueError), placement(pool, 17), pool.reserve(257):
            self.fail("allocation should not fit")
        with pool.reserve(257):
            self.assertEqual(pool.tables[0][0,:3].tolist(), [1,2,3])

    def test_static_metadata_owned_by_one_unused_round_graph(self):
        from hybridinfer.backends.vllm_ascend.ascend950.pages import Group, Pages
        from hybridinfer.backends.vllm_ascend.ascend950.steps import StepGraphs
        from hybridinfer.backends.vllm_ascend.ascend950.rank import create
        pool = Pages([Group(128, 16), Group(32, 1, True)], 128, 2048, "cpu", Mock())
        rank = NS(pages=pool, draft=NS(noise=0))
        a,b = StepGraphs(rank),StepGraphs(rank)
        a.bind_metadata_inputs()
        with self.assertRaisesRegex(RuntimeError, "before graph capture"):
            a.bind_metadata_inputs()
        with pool.reserve(128):
            with self.assertRaises(RuntimeError):
                b.bind_metadata_inputs()
        b.bind_metadata_inputs()
        for x, y in zip(a.stable_inputs,b.stable_inputs):
            self.assertNotEqual(x.data_ptr(),y.data_ptr())
        pos,slots,seq = a.stable_inputs
        self.assertEqual((pos.shape,slots.stride(),seq.shape), ((6,),(16,1),(1,)))
        self.assertEqual((pos.dtype,slots.dtype,seq.dtype),(torch.int64,torch.int64,torch.int32))
        with self.assertRaisesRegex(ValueError, "stable_metadata"):
            create(dict(stable_metadata=True, target_metadata=True, dspark=True))

    def test_ablation_binds_only_between_requests(self):
        from benchmarks.ds41_align import Variant, schedule
        target = NS(inline_start=None, pages=NS(live=0), steps=NS(round="round"),
                    round_forward="old", target_metadata="old-owner", full_decode_context=True)
        base = Variant(target, "base")
        with base.bind(target):
            self.assertEqual(target.round_forward, "round")
            self.assertIsNone(target.target_metadata)
        self.assertEqual(target.round_forward, "old")
        self.assertEqual(target.target_metadata, "old-owner")
        target.inline_start = 0
        with self.assertRaisesRegex(RuntimeError, "idle"), base.bind(target):
            self.fail("graph should not be rebound")
        order = [(rep,arm) for rep,_,arm in schedule(["a","b"],3)]
        self.assertEqual(order, [(0,"a"),(0,"b"),(1,"a"),(1,"b"),(2,"b"),(2,"a"),(3,"a"),(3,"b")])

    def test_analysis_never_passes_a_repeated_prompt_with_bad_probes(self):
        from pathlib import Path
        from unittest.mock import patch
        from benchmarks.ds41_align import schedule
        try:
            import hybridrsi.experiment
        except ModuleNotFoundError as exc:
            if exc.name != "hybridrsi":
                raise
            self.skipTest("HybridRSI is optional outside the paired evaluation")
        from benchmarks.ds41_align_report import report
        from benchmarks.ds41_stock_parity import load
        root = Path(__file__).resolve().parents[1]/"benchmarks"/"data"
        stock = load(root/"ds41-stock-replay.jsonl.gz")
        old = load(root/"ds41-compiled.jsonl.gz")
        frozen = load(root/"ds41-stock-repeat.jsonl.gz")
        arms = ["base","producer","stable"]
        def events(name):
            return [r for r in old if r["event"] == name and r.get("length")==6144]
        reqs = [r for r in events("request") if r["mode"]=="dspark_inline_heads_graph"]
        data = [dict(old[0], arms=arms, primary="base", repeats=4, capacity=264192),
                dict(events("prefix")[0], reference=reqs[0]["output_digest"])]
        data.extend(dict(r,mode="clean",hits=r["hits"] if r["rep"] else 0) for r in reqs[:6])
        data.extend(events("prompt_probe"))
        mark = len(data)
        for rep, order, mode in schedule(arms,4):
            data.append(dict(reqs[rep], event="paired", order=order, mode=mode, replays=11))
        for arm in arms:
            data.extend(dict(r,event="resident_probe",mode=arm) for r in events("prompt_probe"))
        data.append(old[-1])
        with patch("benchmarks.ds41_align_report.load",side_effect=[data,stock,frozen]*2):
            summary = report("direct","engine")
            self.assertEqual(set(summary["evaluations"]), {"producer","stable"})
            self.assertFalse(summary["fresh_screen_passed"])
            self.assertFalse(summary["probes_passed"])
            data[mark+3]["order"]=2
            with self.assertRaisesRegex(ValueError, "replay order"):
                report("direct","engine")

    def test_each_candidate_alternates_against_the_same_control(self):
        from benchmarks.ds41_align import schedule
        rows = list(schedule(["base","producer","stable"], 6))
        self.assertEqual(len(rows), 21)
        for name in ("producer","stable"):
            for rep in range(1,7):
                group = [arm for r, _, arm in rows if r == rep and arm in ("base", name)]
                self.assertEqual(group, ["base",name] if rep%2 else [name,"base"])

    def test_trace_comparison_keeps_distinct_causal_stages(self):
        from benchmarks.ds41_cache_compare import trace_diff
        sample = dict(start=7040, count=119, positions="p", tokens="t", history="h", tables=[[1]],
                      slot_hash=["s"], hidden=["a","b"],
                      pages={"layers.14.attn":"f", "layers.2.attn":"f"})
        left = dict(prefill=[sample], decode=[sample,sample])
        right = dict(prefill=[dict(sample, tables=[[2]], slot_hash=["other"],
                                   pages={k:"x" for k in sample["pages"]})],
                     decode=[sample,dict(sample, tokens="u")])
        changes = trace_diff(left,right)
        self.assertEqual(changes["decode"]["tokens"],2)
        self.assertEqual(changes["prefill"]["tables"],1)
        self.assertIsNone(changes["prefill"]["hidden"])
        self.assertEqual(changes["closed_pages"][0]["first"],"layers.2.attn")

    def test_capture_closed_pages_and_release_hooks(self):
        group = NS(uses_slot_mapping=True, block_size=4, sliding_window_reach=0, layer_names=["a"])
        cache = NS(kv_cache_groups=[group], num_blocks=5)
        raw = torch.arange(40, dtype=torch.bfloat16).view(10, 4)
        cfg = NS(compilation_config=NS(static_forward_context={"a": NS(kv_cache=(raw, None))}))
        tr = CacheTrace(cache, cfg, True)
        runner = NS(sample=Mock(), model_state=NS(lookback_token_ids=torch.tensor([[-1]*3]),
                    block_tables=(torch.tensor([[1, 4, 3, 0]]),), slot_mappings=torch.arange(10)[None, :]))
        saved = runner.sample
        tr.stock(runner)
        batch = NS(input_ids=torch.arange(10), positions=torch.arange(10), num_tokens=10)
        hidden = torch.ones(10, 2)
        runner.sample(hidden, batch, None)
        row, = tr.finish()["prefill"]
        self.assertIs(runner.sample, saved)
        self.assertEqual(describe(cache)[0]["block"], 4)
        self.assertEqual(row["tables"], [[1, 4, 3]])
        self.assertEqual(row["pages"], {"a": [bits(raw[8:10])]})
        self.assertEqual(row["hidden"][0], bits(hidden[:1]))
        self.assertNotIn("input_ids", row)
