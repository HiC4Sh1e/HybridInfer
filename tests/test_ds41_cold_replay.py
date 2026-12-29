"""CPU contracts for diagnostics. The kernel and graph correctness tests require TP8."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"torch is optional for CPU front end")
class FirstUse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import ds41_cold_replay
        cls.c=ds41_cold_replay

    def fixture(self):
        ls=[NS() for _ in range(40)]
        for i in (2,8,14,20):
            r=1 if i==20 else 2
            ls[i].attn=NS(r=r,produce=True,keys=torch.full((1,4096//r,128),3,dtype=torch.bfloat16),
                          kv=torch.full((1,4096//r,512),2,dtype=torch.bfloat16))
        return NS(stop_pos=4088,model=NS(layers=ls))

    def test_rejection_can_precede_text_change(self):
        self.assertEqual(self.c.first_diff([5],[5,7]),2)
        a=([1,2,3],[[55,1,2]])
        b=([1,2,3],[[55,0,1],[56,0,1]])
        self.assertEqual(self.c.compare_runs(a,b),dict(ok=False,first_round=1,first_token=None))
        self.assertEqual(self.c.compare_runs(a,a),dict(ok=True,first_round=None,first_token=None))

    def test_even_odd_and_upper_boundary(self):
        for p in (1024,1025,4087):
            e=self.fixture()
            self.c.empty_future(e,p,"future")
            for _,r,k,t in self.c.producer_tensors(e):
                start,end=p//r,(p+1280+r-1)//r
                self.assertTrue(torch.all(t[:,:start]==(2 if k=="kv" else 3)))
                self.assertFalse(torch.count_nonzero(t[:,start:end]))
                self.assertTrue(torch.all(t[:,end:]!=0))
        with self.assertRaises(ValueError):
            self.c.empty_future(e,4088,"keys")

    def test_isolate_one_tensor_only(self):
        e=self.fixture()
        self.c.empty_future(e,1024,"L8-keys")
        for l,r,k,t in self.c.producer_tensors(e):
            self.assertEqual(bool(torch.any(t==0)),l==8 and k=="keys")

    def test_before_restore_and_roll_back(self):
        e=self.fixture()
        target=e.model.layers[20].attn.kv
        class Cache:
            pos=1152
            def restore(self):
                target.fill_(7)
        w=NS(cache=Cache())
        scope=self.c.Isolation(e)
        with self.assertRaises(RuntimeError):
            with scope.active(w,"kv"):
                w.cache.restore()
                self.assertTrue(torch.all(target[:,:1152]==7))
                self.assertFalse(target[:,1152].any())
                raise RuntimeError("stop")
        w.cache.restore()
        self.assertTrue(torch.all(target==7))
        with self.assertRaises(ValueError):
            scope.apply("unrecognized",1152)

    def test_workspace_capture_keeps_nonzero_scale_padding(self):
        scale=torch.tensor([127,127,127],dtype=torch.uint8)
        e=self.fixture()
        scope=self.c.Isolation(e)
        with patch.object(self.c,"scratch",return_value=[("draft_attn","1.sa_qr",scale)]),patch.object(self.c,"sync"):
            scope.freeze()
        scale.fill_(3)
        scope.apply("draft_attn:sa_qr",1152)
        self.assertTrue(torch.all(scale==127))
        self.assertEqual(self.c.fingerprint(scale),self.c.fingerprint(scale.clone()))

    def test_no_candidate_before_all_local_pass(self):
        r=self.c.Run.__new__(self.c.Run)
        observed=[]
        r.args=NS(task="matrix",lengths=[524288,6144,131072])
        r.rep=r.zh=r.en=[]
        r.load=lambda n:observed.append(n)
        r.query=lambda *a:([],[])
        r.pair=lambda *a:True
        r.probe_aa=lambda *a:False
        r.predecessor=lambda *a:(True,([],[]))
        r.detail=lambda *a:None
        r.emit=lambda *a,**kw:None
        self.assertFalse(r.qualify("none"))
        self.assertEqual(observed,r.args.lengths)

    def test_full_bank_digest_excludes_only_uncommitted_rows(self):
        e=self.fixture()
        c=self.c
        before=c.bank_snapshot(e,1153)
        c.empty_future(e,1153,"future")
        self.assertEqual(c.bank_snapshot(e,1153),before)
        e.model.layers[8].attn.keys[0,575,-1]=5
        after=c.bank_snapshot(e,1153)
        self.assertEqual([name for name in before if before[name]!=after[name]],["8.keys"])

    def test_oracle_records_first_real_request_and_requires_new_process(self):
        c=self.c
        r=c.Run.__new__(c.Run)
        r.e=self.fixture()
        r.w=NS(cache=NS(pos=1152))
        r.trials=0
        r.load=lambda n:None
        r.rep,r.zh,r.en=[1],[2],[3]
        order=[]
        r.query=lambda tag,*_:(order.append(tag),tag)
        r.pair=lambda tag,a,b,*_:a==b
        r.emit=lambda *_,**kw:None
        with patch.object(c,"compare_state",return_value={}):
            self.assertTrue(r.oracle(6144,"zh","none"))
        self.assertEqual(order[:3],["zh","zh","en"])
        r.trials=1
        with self.assertRaises(ValueError):
            r.oracle(6144,"en","none")
