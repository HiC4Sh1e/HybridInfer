"""Host tests for real-cache admission, packet gates and request boundaries."""
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, CAPACITY, PrefixKV, prefill, validate
from hybridinfer.experiments.ds41_multi_bench import flags, prompts_for
from hybridinfer.backends.tpot41.ascend950.ds41_runtime import DeepSeekBatch, batch_plan, controls, single_plan


def engine():
    def layer(i, ratio):
        return NS(attn=NS(layer=i, produce=True, r=ratio, keys=torch.zeros(1, 2048, 2),
                          kv=torch.zeros(1, 2048, 3), tail=None))
    model = NS(position=BASE, layers=[layer(2, 2), layer(20, 1)], shared={},
               hash=NS(history=torch.zeros(3), position=BASE))
    draft = NS(stages=[NS(ring=torch.zeros(8)) for i in range(3)], position=BASE)
    journal = NS(cap=2048, rings=torch.zeros(2, 8))

    def prefill(ids, *, start_pos):
        end = start_pos + ids.size(1)
        for l in model.layers:
            a = l.attn
            for key in (a.keys, a.kv):
                key[:, start_pos//a.r:end//a.r] = ids[0, -1]
        draft.position = model.position = model.hash.position = end
        model.layers[0].attn.tail = ids[:, -1:].clone() if end % 2 else None
        draft.stages[1].ring.fill_(end)
        journal.rings.fill_(end)
        model.hash.history.fill_(end)
        return ids[:, -1:] + 1

    return NS(model=model, journal=journal, draft=draft, cfg=NS(vocab_size=128),
              _restore_base_1024=lambda: setattr(model, "position", BASE), device="cpu",
              rank=0, stop_pos=2040, _prefill_tokens=prefill)


class TestPrefix(unittest.TestCase):
    def _chunk_worker(self, b, budget=128):
        e = engine()
        e.model.head = object()
        e.reducer = NS(check=lambda: None)
        e.eos_id = 127
        w = DeepSeekBatch.__new__(DeepSeekBatch)
        w.engine, w.cache = e, PrefixKV(e, "test", prefill_chunk=budget)
        w._check = lambda: None
        w.lanes = [e] + [engine() for _ in range(b-1)]
        for lane in w.lanes:
            lane.model.head, lane.reducer = e.model.head, e.reducer
            lane.journal.bank = torch.zeros(1)
            lane._seed_graph_state = lambda pos, anchor: None
        w.starts = []
        w.fusion, w.batch_mode = "adaptive", "tp8"
        w.graphs = {(b, "tp8"): object(), (b, "both"): object()}
        return w

    def test_chunked_prefill_odd_tail_and_exact_hit(self):
        w = self._chunk_worker(2)
        prefix = [1, 2, 3, 4]
        w.pin(prefix)
        prompts = [prefix, prefix + [5]*128 + [6]*128 + [7]]
        with patch.object(w.engine, "_prefill_tokens", wraps=w.engine._prefill_tokens) as calls:
            chunks = w.prepare_chunks(prompts)
            first = next(chunks)
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertEqual((first.slot, first.cache_hits, first.processed, first.remaining),
                             (1, 4, 132, 129))
            with self.assertRaisesRegex(ValueError, "no prepared"):
                w.reset()
            prompts[1][-1] = 42
            events = [first, *chunks]
            self.assertEqual([c.kwargs["start_pos"] for c in calls.call_args_list],
                             [BASE+4, BASE+132, BASE+260])
            self.assertEqual([c.args[0].shape[0] for c in calls.call_args_list], [1]*3)
        self.assertEqual([ev.chunk_tokens for ev in events], [128, 128, 1, 0])
        self.assertEqual([ev.batch_ready for ev in events], [False]*3 + [True])
        self.assertEqual([x[1].item() for x in w.starts], [5, 8])
        self.assertEqual(w.starts[1][3][0][1].item(), 7)
        self.assertIs(w.reset(), w.graphs[2, "both"])

    def test_prefill_abort_and_stale_iterators(self):
        w = self._chunk_worker(1)
        prompts = [[5]*300]
        job = w.prepare_chunks(prompts)
        next(job)
        job.close()
        with self.assertRaisesRegex(ValueError, "no prepared"):
            w.reset()
        for change in (lambda: w.prepare([[3, 4]]), lambda: w.pin([1, 2]),
                       lambda: w.cache.invalidate()):
            stale = w.prepare_chunks(prompts)
            next(stale)
            change()
            with self.assertRaisesRegex(RuntimeError, "stale"):
                next(stale)
        self.assertEqual(w.prepare(prompts), [0])
        self.assertEqual(w.starts[0][1].item(), 6)

    def test_prefill_chunk_budget_and_continuation(self):
        from hybridinfer.backends.tpot41.ascend950.ds41_runtime import create
        for n in (None, False, 0, -128, 63, 255, 128.0):
            with self.assertRaisesRegex(ValueError, "prefill_chunk"):
                create(dict(model_dir="fake", prefill_chunk=n))
        w = self._chunk_worker(1)
        e = w.engine
        with patch.object(e, "_prefill_tokens", wraps=e._prefill_tokens) as calls:
            w.pin([1]*258)
            self.assertEqual([c.args[0].shape[1] for c in calls.call_args_list], [128, 128, 2])
        it = w.cache.admit_chunks([1]*516)
        self.assertEqual(next(it), (386, 258, None))
        w.cache.admit([1]*258)
        with self.assertRaisesRegex(RuntimeError, "prefix bank"):
            next(it)

    def test_resident_prefixes_are_slot_local_and_graph_tail_is_eager(self):
        w = self._chunk_worker(4)
        calls = []
        def graph(e, ids, pos, final):
            calls.append((id(e), len(ids), final))
            value = prefill(e, ids, pos)
            return value if final else None
        w.cache.graphs = graph
        w.cache.prefill_chunk = 32
        prefixes = [[7, 8], [7, 8, 7, 8], [7, 8], [7, 8, 7, 8, 7, 8]]
        def install(bank, path, ids):
            bank.extend(ids)
        with patch.object(PrefixKV, "load", autospec=True, side_effect=install) as load:
            w.load_prefixes([(None, p) for p in prefixes])
            self.assertEqual(load.call_count, 3)
        prompts = [p + [j + 1] * (64 + j % 2) for j, p in enumerate(prefixes)]
        events = []
        with patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.copy_prefix") as copy:
            list(w.prepare_chunks(prompts, observer=lambda *args: events.append(args)))
            copy.assert_not_called()
        self.assertEqual([j for k, j, _ in events if k == "ready"], [3, 2, 1, 0])
        self.assertEqual([s[1].item() for s in w.starts], [2, 3, 4, 5])
        self.assertEqual(calls, [(id(w.lanes[j]), 32, last and j % 2 == 0)
                                 for j in (3, 2, 1, 0) for last in (False, True)])
        self.assertEqual(w.prepare(prompts), list(map(len, prefixes)))
        self.assertEqual(w.prepare([[3, 4]] * 4), [0] * 4)
        self.assertFalse(w.resident)

    def test_suffix_handles_are_bound_to_the_installed_slot(self):
        w = self._chunk_worker(2)
        entries = [(None, [1, 2]), (None, [3, 4, 5, 6])]
        with patch.object(PrefixKV, "load", lambda bank, path, ids: bank.extend(ids)):
            handles = w.load_prefixes(entries)
        request = dict(suffix_ids=[[7,8],[9,10]], prefix_ids=handles, max_new_tokens=1)
        with patch.object(PrefixKV, "match", side_effect=AssertionError):
            result = w.infer(request)
        self.assertEqual(result["cache_hits"], [2,4])
        self.assertEqual(result["token_ids"], [[9],[11]])
        with self.assertRaisesRegex(ValueError, "stale prefix"):
            w.infer(dict(request, prefix_ids=list(reversed(handles))))
        with self.assertRaisesRegex(ValueError, "token_ids"):
            w.infer(dict(request, token_ids=[[7],[8]]))
        with self.assertRaisesRegex(ValueError, "capacity|exceeds"):
            w.infer(dict(request, suffix_ids=[[1]*1015,[1]]))
        w.cache.extend([5,6])
        with self.assertRaisesRegex(ValueError, "stale prefix"):
            w.infer(request)
        w.pin([1,2])
        self.assertFalse(w.resident or w._prefix_ids or w._pinned_tokens)
        with self.assertRaisesRegex(ValueError, "stale prefix"):
            w.infer(request)

    def test_mixed_dispatch_only_if_captured(self):
        w = self._chunk_worker(2)
        w.starts = [(BASE+6144, None, {}, []), (BASE+524288, None, {}, [])]
        w.prepared_generation = w.cache.generation
        with patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime._restore_rings"):
            self.assertIs(w.reset(),w.graphs[2,"both"])
            w.graphs[2,"both_v11"] = object()
            self.assertIs(w.reset(),w.graphs[2,"both_v11"])
            w.starts[1] = (BASE+524289, None, {}, [])
            self.assertIs(w.reset(),w.graphs[2,"both"])
            w.starts[1] = (BASE+524288, None, {}, [])
            w.graphs[2,"lanes_v13_v11"] = object()
            self.assertIs(w.reset(),w.graphs[2,"lanes_v13_v11"])
            w.starts[0] = (BASE+33000, None, {}, [])
            self.assertIs(w.reset(),w.graphs[2,"both"])

    def test_lookahead_is_mapped_before_launch_even_with_divergent_acceptance(self):
        w = self._chunk_worker(2)
        w.resident = ()
        e = w.engine
        e.stop_pos = 131064
        e.journal.cap = e.stop_pos+8
        begin = BASE+2
        w.starts = [(begin, torch.tensor(1), {}, [])]*2
        w.prepare = lambda prompts, prefill_mode: [0,0]
        coverage, positions, packets = [], [begin,begin], {}
        def reserve(cursors, extra):
            coverage.append([p+extra for p in cursors])
            return extra//6
        w._cover = reserve
        e.journal.paged = NS(pool=NS(capacity=None))
        def enqueue(i):
            packet = np.zeros((2,10),dtype=np.int64)
            for j,keep in enumerate((1,6)):
                self.assertLessEqual(positions[j]+6,coverage[-1][j])
                positions[j] += keep
                packet[j].view("<i4")[:3] = [positions[j],keep,keep-1]
                packet[j,4:] = [127]*6
            packets[i] = packet
        w.reset = lambda mode: NS(enqueue=enqueue,read=packets.pop)
        request = dict(token_ids=[[1,2],[3,4]], max_new_tokens=2049)
        result = w.infer(request,ignore_eos=True,decode_window=128)
        self.assertEqual([len(row) for row in result["token_ids"]],[2049]*2)
        self.assertFalse(packets)
        self.assertGreater(len(coverage),3)
        positions[:] = [begin,begin]
        self.assertEqual(w.infer(request)["token_ids"],[[1],[1]])
        self.assertFalse(packets)

    def test_graph_chunk_selection(self):
        from hybridinfer.backends.tpot41.ascend950.ds41_runtime import create
        for width in (0, -1, 32, 63, 64, 256, 128.0, True):
            with self.assertRaisesRegex(ValueError, "prefill_chunk"):
                create(dict(model_dir="fake", prefill_chunk=width, prefill_graph=True))
        with self.assertRaisesRegex(ValueError, "boolean"):
            create(dict(model_dir="fake", prefill_graph="yes"))

    def test_explicit_mixed_index_plan(self):
        w = self._chunk_worker(2)
        w.resident = ()
        with patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime._capture") as capture, \
                patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.set_plan") as restore:
            label = w.capture_index_plan(("v13", "v11"))
            self.assertEqual(label, w.capture_index_plan(("v13", "v11")))
            capture.assert_called_once_with(w.lanes, ("v13","v11"), False, "both")
            self.assertEqual(restore.call_count, 2)
            with self.assertRaisesRegex(ValueError, "capture plan"):
                w.capture_index_plan(("v13", "unknown"))
            w.starts = [object()]
            with self.assertRaisesRegex(ValueError, "nonempty"):
                w.capture_index_plan(("v11", "v13"))

    def test_single_plan(self):
        available = {"tp8","v14","v11","v19"}
        self.assertEqual([single_plan(n,available) for n in (6144,65535,65536,262144,524288,524289)],
                         ["v14","tp8","v19","v19","v19","v11"])
        self.assertEqual([single_plan(k * 1024) for k in (6, 16, 64, 128, 256, 512)],
                         ["tp8", "tp8", "rows", "reindex", "rows", "rows"])
        self.assertEqual([single_plan(k * 1024, {"tp8", "v11"}) for k in (6, 16, 64, 128, 256, 512)],
                         ["tp8", "tp8", "v11", "v11", "v11", "v11"])
        self.assertEqual([single_plan(k * 1024, {"tp8", "v11", "v13"})
                          for k in (1, 6, 16, 32, 64, 128, 256, 512)],
                         ["tp8", "v13", "v13", "tp8", "v11", "v11", "v11", "v11"])
        self.assertEqual([single_plan(n, {"tp8", "v11", "v13", "v14"})
                          for n in (6143, 6144, 16384, 16385, 65535, 65536, 524288)],
                         ["tp8", "v14", "v14", "tp8", "tp8", "v11", "v11"])
        self.assertEqual(batch_plan([6144, 16384], "adaptive"), "both_v13")
        self.assertEqual(batch_plan([6144, 65536], "adaptive"), "both")
        self.assertEqual(batch_plan([65536, 524288], "adaptive"), "both_v11")
        self.assertEqual(batch_plan([6144, 16384], "moe"), "moe")

    def test_known_sequence_rejects_shared_corruption(self):
        from hybridinfer.experiments.ds41_guard import check_reference
        pk = np.zeros((2, 1, 10), dtype="<i8")
        pk.view("<i4")[:, :, 1] = 6
        starts = [(7168, torch.tensor([35]), None, None)]
        with patch("hybridinfer.experiments.ds41_guard._agree", lambda e, fail: fail):
            with self.assertRaisesRegex(RuntimeError, "known repeat"):
                check_reference(None, pk, starts)
            pk[:, 0, 4:] = np.resize([406, 345, 420, 334], (2, 6))
            check_reference(None, pk, starts)

    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.DeepSeekBatch")
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.capture_single")
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.model_identity", return_value="test")
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.open_engine")
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_pages.attach")
    @patch("hybridinfer.backends.tpot41.ascend950.ds41._capture")
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.set_plan")
    def test_optimized_factory(self, plan, single, attach, open_engine, identity, capture, worker):
        from hybridinfer.backends.tpot41.ascend950.ds41_runtime import create
        e = open_engine.return_value
        e.normal_attn.lib = NS(ag_run_normal_tiles=True)
        e.target_moe.lib = NS(project_ffn_tp8_batch_bf16=True)
        create(dict(model_dir="fake"))
        open_engine.assert_called_once_with("fake", 1 << 20)
        attach.assert_called_once_with(e, page_mib=16, share=True, max_slots=8,
                                       prefix_hit_rate=0.95, private_keys=False)
        self.assertEqual(capture.call_args.kwargs["variants"], ("v11", "v14"))
        self.assertEqual(worker.call_args.kwargs["fusion"], "adaptive")
        self.assertEqual(worker.call_args.kwargs["batch_prefill"], "serial")
        e.normal_attn.lib.ag_run_normal_overlap = True
        e.target_moe.lib.project_ffn_tp8_dual = True
        e.indexed_attn.lib = NS(ds41_local_allow_rows=lambda: 2,
                                ds41_index_select_workers=lambda: 30)
        create(dict(model_dir="fake"))
        self.assertEqual(capture.call_args.kwargs["variants"], ("v11", "v14", "v19"))
        self.assertEqual(worker.call_args.kwargs["batch_kernel"], "flow_wire")
        self.assertEqual(worker.call_args.kwargs["batch_long_index"], "v19")
        create(dict(model_dir="fake", variants=("v11",), batch_kernel="stock", batch_long_index="v11"))
        self.assertEqual(capture.call_args.kwargs["variants"], ("v11",))
        self.assertEqual(worker.call_args.kwargs["batch_kernel"], "stock")
        self.assertEqual(worker.call_args.kwargs["batch_long_index"], "v11")
        for obsolete in ("strict", "paired"):
            with self.assertWarnsRegex(UserWarning, "B=1"):
                create(dict(model_dir="fake", batch_prefill=obsolete))
            self.assertEqual(worker.call_args.kwargs["batch_prefill"], "serial")
            self.assertEqual(worker.call_args.kwargs["fusion"], "adaptive")
        create(dict(model_dir="fake", optimized=False))
        self.assertEqual(capture.call_args.kwargs["variants"], ())
        self.assertEqual(worker.call_args.kwargs["fusion"], "none")
        self.assertEqual(worker.call_args.kwargs["batch_prefill"], "serial")
        e.target_moe.lib = NS()
        create(dict(model_dir="fake"))
        self.assertEqual(capture.call_args.kwargs["variants"], ())
        self.assertEqual(worker.call_args.kwargs["fusion"], "none")
        self.assertEqual(worker.call_args.kwargs["batch_prefill"], "serial")
        with self.assertRaisesRegex(ValueError, "rebuild"):
            create(dict(model_dir="fake", optimized=True))

    def test_serial_prefill_retains_batched_decode_and_slot_order(self):
        for b in (1, 2, 4, 8):
            with self.subTest(batch=b):
                w = self._chunk_worker(b)
                e = w.engine
                prefix = [9, 8, 7, 6]
                w.pin(prefix)
                prompts = [prefix + [10+j]*128 for j in range(b)]
                # Exercise the old fast-path shape without a reference observer.
                with patch.object(e, "_prefill_tokens", wraps=e._prefill_tokens) as calls:
                    result = w.infer(dict(token_ids=prompts, max_new_tokens=1))
                    self.assertEqual([tuple(c.args[0].shape) for c in calls.call_args_list],
                                     [(1, 128)] * b)
                self.assertEqual(result["cache_hits"], [4] * b)
                self.assertEqual(result["token_ids"], [[11+j] for j in range(b)])
                self.assertIs(w.reset(), w.graphs[b, "both" if b > 1 else "tp8"])
                for j, lane in enumerate(w.lanes):
                    self.assertEqual(lane.model.layers[0].attn.kv[0, 513, 0], 6)
                    self.assertEqual(lane.model.layers[0].attn.kv[0, 514, 0], 10+j)
                for mode in ("paired", "strict"):
                    with self.assertWarnsRegex(UserWarning, "B=1"):
                        old = w.infer(dict(token_ids=prompts, max_new_tokens=1, prefill_mode=mode))
                    self.assertEqual(old, result)
                with self.assertRaisesRegex(ValueError, "serial"):
                    w.prepare(prompts, prefill_mode="invalid")
                self.assertEqual(len(w.starts), b)

    def test_prefill_kernel_rejects_nested_ids(self):
        e = engine()
        with self.assertRaisesRegex(ValueError, "B=1"):
            prefill(e, [[1], [2]], BASE)
        self.assertEqual(e.model.position, BASE)

    def test_admission_and_suffix_rollback(self):
        e = engine()
        c = PrefixKV(e, "checkpoint")
        ids = [1, 2, 3, 4]
        with self.assertRaises(ValueError):
            c.extend(ids[:-1])
        self.assertEqual(0, c.extend(ids))
        ids[-1] = 32
        self.assertFalse(c.match(ids))
        anchor, hit = c.admit([1, 2, 3, 4, 5, 6])
        self.assertEqual((7, 4), (anchor.item(), hit))
        e.model.layers[0].attn.tail = torch.ones(2)
        anchor, hit = c.admit([1, 2, 3, 4])
        self.assertEqual((5, 4), (anchor.item(), hit))
        self.assertIsNone(e.model.layers[0].attn.tail)
        self.assertEqual(e.model.position, BASE+4)
        self.assertEqual(e.draft.stages[1].ring[0], BASE+4)
        self.assertEqual(c.extend([1, 2, 3, 4, 7, 8]), 4)
        self.assertEqual(c.admit([1, 2, 8, 8])[1], 0)
        self.assertFalse(c.tokens)

    @patch("hybridinfer.backends.tpot41.ascend950.ds41.sync", lambda: None)
    def test_disk_identity_rank_and_occupied_rows(self):
        c = PrefixKV(engine(), "v1")
        ids = [9, 2, 4, 5]
        c.extend(ids)
        with TemporaryDirectory() as d:
            c.store(d)
            e = engine()
            test = PrefixKV(e, "v2")
            with self.assertRaises(ValueError):
                test.load(d, ids)
            test.identity = "v1"
            with self.assertRaises(ValueError):
                test.load(d, [9, 2, 4, 6])
            test.load(d, ids)
            self.assertEqual(test.admit(ids)[0].item(), 6)
            self.assertEqual(e.model.layers[0].attn.kv[0, 513, 0], 5)
            self.assertEqual(e.model.layers[0].attn.kv[0, 514, 0], 0)
            self.assertEqual(e.model.hash.history[0], BASE+4)

    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.set_plan")
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime.fork_lane", side_effect=lambda e: engine())
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime._capture")
    @patch("hybridinfer.backends.tpot41.ascend950.ds41_runtime._restore_rings")
    def test_adaptive_graphs_and_explicit_reference(self, restore, capture, fork, plan):
        e = engine()
        capture.side_effect = lambda lanes, mode, shared, fusion="none": (mode, shared, fusion)
        worker = DeepSeekBatch(e, PrefixKV(e, "checkpoint"), {}, (2, 4), fusion="adaptive")
        worker._check = lambda: None
        worker.prepared_generation = worker.cache.generation
        for lane in worker.lanes:
            lane._seed_graph_state = lambda pos, anchor: None
        worker.starts = [(BASE+n, None, {}, []) for n in (6144, 16384, 65536, 131072)]
        self.assertEqual(worker.reset(2), ("v13", False, "both"))
        self.assertEqual(worker.reset(2, "tp8"), ("tp8", False, "none"))
        self.assertEqual(worker.reset(4), ("v11", True, "both"))
        self.assertEqual(worker.reset(4, "both"), ("tp8", True, "both"))
        worker.starts.reverse()
        self.assertEqual(worker.reset(2), ("v11", False, "both"))
        self.assertEqual(capture.call_count, 8)
        with self.assertRaisesRegex(ValueError, "empty"):
            batch_plan([], "adaptive")

    def test_no_silent_truncation(self):
        ids = [0] * 524288
        validate(ids, 2, CAPACITY, 169*6)
        for bad, extra in ((ids, 170*6), ([False], 0), ([-1], 0), ([2], 0), ([], 0)):
            with self.assertRaises(ValueError):
                validate(bad, 2, CAPACITY, extra)

    def test_replacing_bank_invalidates_prepared_request(self):
        worker = DeepSeekBatch.__new__(DeepSeekBatch)
        worker.engine = e = engine()
        worker._check = lambda: None
        worker.lanes = [e]
        worker.starts = []
        worker.cache = PrefixKV(e, "checkpoint")
        worker.batch_mode = "tp8"
        worker.graphs = {(1, "tp8"): object()}
        worker.cache.extend([1, 2])
        self.assertEqual(worker.prepare([[1, 2, 3, 4]]), [2])
        worker.cache.extend([1, 2, 7, 8])
        with self.assertRaisesRegex(RuntimeError, "bank changed"):
            worker.reset()

    def test_pattern(self):
        tok = NS(encode=lambda s, **kw: NS(ids=list(map(ord, s.split()))))
        ids = [17] + list(map(ord, "ABCD")) * 1600 + [12, 13]
        prompts = prompts_for(NS(tokenizer=tok), ids, 8)
        self.assertEqual(len({tuple(x) for x in prompts}), 8)
        for p in prompts:
            self.assertEqual((len(p), p[:-128], p[-2:]), (len(ids), ids[:-128], [12, 13]))

    def test_packet_gate_and_ragged_eos(self):
        ref = np.zeros((2, 2, 10), dtype="<i8")
        c = ref.view("<i4")
        c[0, :, :3] = [[1030, 2, 1], [1029, 1, 0]]
        c[1, :, :3] = [[1032, 2, 1], [1031, 2, 1]]
        ref[0, :, 4:6] = [[10, 99], [11, 33]]
        ref[1, :, 4:6] = [[42, 13], [12, 13]]
        self.assertEqual(controls(ref)[0, 0, 0], 1030)
        self.assertFalse(flags(ref, ref, 1028).any())
        bad = ref.copy()
        bad[0, 1, 9] += 1
        self.assertEqual(flags(bad, ref, 1028).sum(), 1)
        self.assertTrue(flags(bad, bad, 1029).all())
        worker = DeepSeekBatch.__new__(DeepSeekBatch)
        worker.engine = engine()
        worker.engine.eos_id = 99
        worker.engine.reducer = NS(check=lambda: None)
        worker._check = lambda: None
        worker.prepare = lambda ids, **kw: [0, 0]
        worker.reset = lambda **kw: NS(enqueue=lambda j: None, read=lambda j: ref[j])
        worker.starts = [(1028, torch.tensor(i), None, None) for i in (5, 6)]
        response = worker.infer(dict(token_ids=[[1]*4, [2]*4], max_new_tokens=4))
        self.assertEqual(response["token_ids"], [[5, 10], [6, 11, 12, 13]])
        self.assertEqual(response["rounds"], 2)
