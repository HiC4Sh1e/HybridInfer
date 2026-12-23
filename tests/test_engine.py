"""Small independent attention reference and end-to-end lifecycle checks."""
import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from hybridinfer import ContinuousBatcher, Engine, EngineConfig
from hybridinfer.adapter import create


@torch.inference_mode()
def reference(model, token_ids):
    """Dense, unchunked FP32 reference independent of the two KV paths."""
    cfg = model.cfg
    ids = torch.tensor(token_ids)
    x = model.embedding[ids]
    t = torch.arange(len(token_ids))
    age = t[:,None]-t[None,:]
    slopes = 2.0**(-torch.arange(1,cfg.heads+1) * (8/cfg.heads))
    bias = -age * slopes[:,None,None]
    bias.masked_fill_((age >= cfg.window) | (age < 0), -torch.inf)
    state = []

    def norm(tensor):
        return tensor * (tensor.square().mean(-1,keepdim=True)+1e-5).rsqrt()

    for layer in model.blocks:
        linear = norm(x) @ layer.qkv.T
        q,k,v = [a.reshape(len(t),cfg.heads,-1).transpose(0,1)
                 for a in linear.chunk(3,-1)]
        weights = (q @ k.transpose(1,2) / (q.shape[-1]**0.5)+bias).softmax(-1)
        x = x + (weights @ v).transpose(0,1).reshape_as(x) @ layer.out.T
        gate,up = (norm(x) @ layer.gate_up.T).chunk(2,-1)
        x = x + (gate.sigmoid()*gate*up) @ layer.down.T
        state.append(torch.stack((k,v),dim=0)[:,:,-cfg.window:])
    logits = norm(x[-1]) @ model.lm_head.T
    return logits.argmax(-1).item(),torch.stack(state)


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_dense_reference(self):
        for w in (1,7,32):
            engine = Engine(EngineConfig(window=w,prefill_chunk=11,dim=24,heads=3))
            for n in (1,5,11,17,32,47):
                ids = [i*7%256 for i in range(n)]
                engine.prefill([ids])
                for _ in range(4):
                    token,state = reference(engine.model,ids)
                    self.assertEqual([token],engine.step())
                    cur, = engine._active.values()
                    actual = engine.pages.data[cur.page,:,:,:,-len(ids):]
                    torch.testing.assert_close(actual,state,atol=4e-6,rtol=1e-4)
                    ids.append(token)

    def test_only_prefill_is_serial(self):
        e = Engine(EngineConfig(prefill_chunk=3))
        self.addCleanup(e.close)
        for b in (1, 2, 4, 8):
            with self.subTest(batch=b), patch.object(e.model, "prefill", wraps=e.model.prefill) as calls:
                prompts = [[1, 2, 3, j] for j in range(b)]
                self.assertEqual(e.prefill(prompts), [0] * b)
                self.assertEqual([tuple(c.args[0].shape) for c in calls.call_args_list],
                                 [(1, 3), (1, 1)] * b)
                with patch.object(e, "decode_fn", wraps=e.decode_fn) as decode:
                    self.assertEqual(len(e.decode(2)), b)
                    self.assertEqual(decode.call_args.args[0].shape[0], b)
        with self.assertRaisesRegex(ValueError, "B=1"):
            e.model.prefill(torch.ones(2, 1), e.pages.data[:2], torch.zeros(2))

    def test_ragged_prefix_hits_and_misses(self):
        e = Engine(EngineConfig(window=8,prefill_chunk=11))
        ids = list(range(40))
        self.assertEqual(e.prime(ids[:23]),23)
        e.prime(ids[:29])
        self.assertEqual(e.stats()["prime_tokens"],29)
        prompts = [ids[:23],ids[:24],ids,ids[:29],ids[:22],ids[:23]+[111]]
        self.assertEqual(e.prefill(prompts),[23,23,29,29,0,23])
        batch = e.decode(6)
        cold = Engine(e.config)
        for prompt,result in zip(prompts,batch):
            cold.prefill([prompt])
            self.assertEqual(result,cold.decode(6)[0])
        self.assertEqual(e.stats()["prefill_tokens"],1+11+22+1)

    def test_shared_window_evict_while_referenced(self):
        e = Engine(EngineConfig(prefix_capacity=1,max_batch_size=3))
        e.prime([1,2,3])
        self.assertEqual(e.prefill([[1,2,3]]*3),[3]*3)
        self.assertEqual(e.stats()["free_pages"],3)
        e.prime([11,12])
        self.assertEqual(e.stats()["prefix_evictions"],1)
        self.assertEqual(e.stats()["free_pages"],2)
        result = e.decode(4)
        self.assertEqual(result,[result[0]]*3)
        self.assertEqual(e.stats()["free_pages"],0)
        self.assertEqual(e.stats()["private_writes"],2)
        e.reset()
        e.clear_prefixes()
        self.assertEqual(e.stats()["free_pages"],4)

    def test_continuous_batch(self):
        e = Engine(EngineConfig(max_batch_size=2))
        scheduler = ContinuousBatcher(e)
        prompts = [[37],[1,2,3],[2],[6]]
        e.prime(prompts[1])
        for k,ids in enumerate(prompts):
            scheduler.submit(k,ids,[4,1,3,1][k])
        self.assertTrue(scheduler.cancel(3))
        first = scheduler.tick()
        self.assertEqual([x.prefix_hits for x in first],[0,3])
        self.assertEqual(first[-1].finish_reason,"length")
        self.assertEqual(e.active_ids,(0,))
        second = scheduler.tick()
        self.assertEqual([x.request_id for x in second],[0,2])
        self.assertTrue(scheduler.cancel(2))
        self.assertFalse(scheduler.cancel(2))
        output = [first[0].token_id,second[0].token_id]
        while scheduler.busy:
            output.append(scheduler.tick()[0].token_id)
        self.assertEqual(scheduler.tick(),[])
        e.prefill([prompts[0]])
        self.assertEqual(output,e.decode(4)[0])
        e.reset()
        scheduler.submit(9,prompts[0],4,eos_token_id=output[0])
        self.assertEqual(scheduler.tick()[0].finish_reason,"eos")
        self.assertFalse(scheduler.busy)

    def test_restart_continuous_batch(self):
        cfg = EngineConfig(max_batch_size=2, max_seq_len=8)
        engine = Engine(cfg)
        engine.prime([4,5])
        engine.prefill([[4,5]])
        first, second = engine.decode(2)[0]
        self.assertNotEqual(first, second)
        engine.reset()
        original = ContinuousBatcher(engine)
        original.submit(1,[4,5],5)
        original.submit("1",[4,5],5,eos_token_id=second)
        original.submit("next",[4,5],3,eos_token_id=first)
        original.submit("last",[7,8,9],2)
        original.tick()
        snapshot = json.loads(json.dumps(original.export_state()))
        restored = ContinuousBatcher(Engine(cfg))
        restored.import_state(snapshot)
        self.assertEqual(restored.engine.active_ids,(1,"1"))
        self.assertEqual(tuple(restored.pending),("next","last"))
        self.assertEqual(restored.running[1].remaining,4)
        snapshot["pending"][0]["token_ids"].clear()
        self.assertEqual(original.export_state(),restored.export_state())
        tail = []
        while original.busy:
            reference = original.tick()
            self.assertEqual(restored.tick(),reference)
            tail.extend(reference)
        self.assertFalse(restored.busy)
        self.assertEqual([(r.request_id,r.finish_reason) for r in tail if r.finish_reason],
                         [("1","eos"),("next","eos"),(1,"length"),("last","length")])
        self.assertEqual([r.prefix_hits for r in tail if r.prefix_hits is not None],[2,0])
        self.assertTrue(restored.engine.health())

    def test_failed_scheduler_import_preserves_active_session(self):
        cfg = EngineConfig(max_batch_size=2, max_seq_len=8)
        source = ContinuousBatcher(Engine(cfg))
        for name in ("a","b","c","d"):
            source.submit(name,[3,4],4)
        source.tick()
        target = ContinuousBatcher(Engine(cfg))
        target.submit(8,[9],4)
        target.tick()
        target.submit("waiting",[7],1)
        original = target.export_state()
        pages = target.engine.pages
        for corrupt in (
            lambda s: s["pending"][1].update(id="c"),
            lambda s: s["pending"][0].update(id="a"),
            lambda s: s["pending"][0].update(token_ids=[256]),
            lambda s: s["pending"][0].update(remaining=0),
            lambda s: s["pending"][0].pop("eos_token_id"),
            lambda s: s["running"].reverse(),
            lambda s: s["running"].pop(),
            lambda s: s["running"][0].update(remaining=7),
            lambda s: s["running"][0].update(eos_token_id=-1),
            lambda s: s["running"][0].update(prefix_hits=1),
            lambda s: s["engine"].update(pages=[]),
        ):
            bad = source.export_state()
            corrupt(bad)
            with self.assertRaises(ValueError):
                target.import_state(bad)
            self.assertIs(target.engine.pages,pages)
            self.assertEqual(target.export_state(),original)
        self.assertEqual([e.request_id for e in target.tick()],[8,"waiting"])

    def test_restart_snapshot_with_shared_pages(self):
        a = Engine()
        a.prime([4,5,6])
        a.admit([[1,2,3]],["live"])
        a.decode(4)
        a.admit([[4,5,6]]*2,["pending",99])
        snap = json.loads(json.dumps(a.export_state()))
        b = Engine()
        b.import_state(snap)
        self.assertEqual(a.active_ids,b.active_ids)
        self.assertEqual(a.decode(11),b.decode(11))
        self.assertTrue(b.health())
        unchanged = b.export_state()
        for key,value in [("model","bad"),("pages",[]),("serial",-1)]:
            corrupted = copy.deepcopy(snap)
            corrupted[key]=value
            with self.assertRaises(ValueError):
                b.import_state(corrupted)
            self.assertEqual(b.export_state(),unchanged)

    def test_checkpoint_and_adapter(self):
        e = create({"seed":51})
        req = dict(token_ids=[12,1],max_new_tokens=3)
        cold = e.infer(req)
        self.assertEqual(cold["prefix_hits"],0)
        self.assertEqual(e.stats()["prefix_hits"],0)
        self.assertEqual(e.stats()["prefill_tokens"],2)
        self.assertEqual(e.stats()["prime_tokens"],0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pt"
            torch.save(e.model.state_dict(),path)
            f = create({"seed":50,"checkpoint":str(path)})
            f.import_state(e.export_state())
            warm = f.infer(req)
            self.assertEqual(cold["token_ids"],warm["token_ids"])
            self.assertEqual(warm["prefix_hits"],2)
            self.assertEqual(f.stats()["prefix_hits"],2)
            self.assertEqual(f.stats()["prefill_tokens"],0)
            f.admit([[9, 8]], ["stream"])
            with self.assertRaises(RuntimeError):
                f.infer(req)
            self.assertEqual(f.active_ids, ("stream",))
        with self.assertRaises(ValueError):
            Engine().import_state(e.export_state())

    def test_multi_step_graph_contract(self):
        baseline,custom = Engine(),Engine()
        class Replay:
            calls = 0
            def decode_many(self, ids, states, valid, count):
                self.calls += 1
                generated = []
                for _ in range(count):
                    ids,states,valid = custom.model.decode(ids,states,valid)
                    generated.append(ids)
                return torch.stack(generated,1),states,valid
        custom.decode_fn = Replay()
        for engine in (baseline,custom):
            engine.prefill([[3],[17,4],[0,0]])
        self.assertEqual(custom.decode(10),baseline.decode(10))
        self.assertEqual(custom.step(),baseline.step())
        self.assertEqual(custom.decode_fn.calls,2)

    def test_limits_and_errors(self):
        e = Engine(EngineConfig(max_batch_size=2,max_seq_len=3))
        for prompt in ([],[-1],[256],[1,2,3,4]):
            with self.assertRaises(ValueError):
                e.admit([prompt])
        e.admit([[1,2,3]],[3])
        with self.assertRaises(ValueError):
            e.admit([[1]],[3])
        with self.assertRaises(ValueError):
            e.admit([[1],[1]])
        self.assertEqual(e.active_ids,(3,))
        self.assertEqual(len(e.step()),1)
        with self.assertRaises(ValueError):
            e.step()
        e.close()
        e.close()
        self.assertFalse(e.health())
        with self.assertRaises(RuntimeError):
            e.prime([1])


if __name__ == "__main__":
    unittest.main()
