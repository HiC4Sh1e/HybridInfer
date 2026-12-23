"""Budget, admission, cancellation and restart at real prefill chunk boundaries."""
import copy
import json
import unittest
from unittest.mock import patch

from hybridinfer import ContinuousBatcher, Engine, EngineConfig


class ChunkedTests(unittest.TestCase):
    def make(self, chunk=4, packed=True):
        e = Engine(EngineConfig(window=8, prefill_chunk=chunk, max_batch_size=4),
                   packed_decode=packed)
        self.addCleanup(e.close)
        return ContinuousBatcher(e, chunked_prefill=True)

    def test_existing_decode_keeps_moving_and_new_row_waits(self):
        q = self.make()
        e = q.engine
        q.submit("fast", [3, 4], 6)
        q.submit("long", list(range(12)), 3)
        with patch.object(e.model, "prefill", wraps=e.model.prefill) as fn:
            batches = []
            observed = {"fast": [], "long": []}
            while q.busy:
                fn.reset_mock()
                events = q.tick()
                work = [c.args[0].shape for c in fn.call_args_list]
                self.assertTrue(all(shape[0] == 1 for shape in work))
                self.assertLessEqual(sum(shape[1] for shape in work), 4)
                batches.append([ev.request_id for ev in events])
                for ev in events:
                    observed[ev.request_id].append(ev.token_id)
        self.assertEqual(batches, [["fast"]]*3 + [["fast", "long"]]*3)
        self.assertEqual(e.stats()["prefill_tokens"], 14)
        for name, ids in (("fast", [3, 4]), ("long", list(range(12)))):
            e.prefill([ids])
            self.assertEqual(observed[name], e.decode(len(observed[name]))[0])

    def test_hits_are_free_and_partial_kv_survives_cache_eviction(self):
        q = self.make()
        e = q.engine
        prefix = list(range(13))
        e.prime(prefix)
        q.submit("hit", prefix, 1)
        q.submit("partial", prefix + [8]*9, 1)
        with patch.object(e.model, "predict", wraps=e.model.predict) as predict:
            first, = q.tick()
            self.assertEqual((first.request_id, first.prefix_hits), ("hit", len(prefix)))
            self.assertEqual(e.stats()["prefill_tokens"], 4)
            self.assertEqual(e.active_ids, ())
            e.clear_prefixes()
            self.assertEqual(q.tick(), [])
            predict.assert_not_called()
            last, = q.tick()
            self.assertEqual(predict.call_count, 1)
        self.assertEqual(last.prefix_hits, len(prefix))
        self.assertEqual(e.stats()["prefill_tokens"], 9)
        e.prefill([prefix + [8]*9])
        self.assertEqual(e.step(), [last.token_id])

    def test_cancel_and_partial_restart(self):
        q = self.make(3)
        q.engine.prime([7, 8])
        q.submit("live", [6], 7)
        q.submit("partial", [7, 8] + list(range(10)), 5)
        q.submit("next", [44, 45], 2)
        q.tick()
        snapshot = json.loads(json.dumps(q.export_state()))
        self.assertEqual(snapshot["partial"]["offset"], 4)
        self.assertEqual(snapshot["partial"]["hits"], 2)
        other = self.make(3)
        other.import_state(snapshot)
        for k, value in (("offset", 2), ("hits", -1), ("id", "next"), ("page", "AA==")):
            bad = copy.deepcopy(snapshot)
            bad["partial"][k] = value
            with self.assertRaises(ValueError):
                other.import_state(bad)
            self.assertEqual(other.export_state(), snapshot)
        with self.assertRaisesRegex(ValueError, "budget"):
            self.make(4).import_state(snapshot)
        while q.busy:
            self.assertEqual(other.tick(), q.tick())
        self.assertFalse(other.busy)
        self.assertEqual(other.engine.stats()["prefill_tokens"], 8 + 2)
        q.import_state(snapshot)
        self.assertTrue(q.cancel("partial"))
        self.assertIsNone(q.export_state()["partial"])
        self.assertEqual([x.request_id for x in q.tick()], ["live", "next"])
        self.assertTrue(q.engine.health())

    def test_reject_non_boolean(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            ContinuousBatcher(self.make().engine, chunked_prefill=1)
