"""Bit equality, layout and negative controls. Runs on CPU."""
import unittest
from types import SimpleNamespace as NS
import numpy as np
import torch
from benchmarks.ds41_draft_probe import changes, raw, witness, restore, clone


class ScratchProbe(unittest.TestCase):
    def test_signed_zero_nan_and_different_rows(self):
        v=torch.zeros(5,5120,dtype=torch.bfloat16)
        v[1,0]=float("nan")
        old=v.clone()
        self.assertIsNone(changes(raw(old),raw(v)))
        v[3,159]=-0.0
        v[4,160]=1.
        x=changes(raw(old),raw(v))
        self.assertEqual(x,dict(n=2,rows=[0,0,0,1,1],first=15519,last=20640,lanes=[1,2]))

    def test_equal_logit_output_does_not_hide_stale_read(self):
        ids=torch.arange(40,dtype=torch.int32).reshape(5,8)
        v=dict(ids=ids,shared=torch.ones((5,5120)),down=torch.ones((25,5120)))
        old={(0,k):torch.zeros_like(t) for k,t in v.items()}
        t=torch.ones(2048+30*5120).view(torch.int32)
        trace=t[:96*16].view(96,16)
        trace[:,1:]=ids[:,:3].reshape(1,15)
        trace[:,0]=15
        trace[41,3]=0
        t[2048+5120*5+1]=0
        info=witness(NS(trace=[t]),0,v,old)
        self.assertEqual(info["down"]["old"],1)
        self.assertIsNone(info["shared"]["delta"])
        self.assertEqual(info["old_ids"],1)
        self.assertEqual(info["plan_error"],[41])
        self.assertEqual(info["wrong_ids"],1)

    def test_observed_w13_main_tiles(self):
        ids=torch.arange(40,dtype=torch.int32).reshape(5,8)
        v=dict(ids=ids,shared=torch.ones((5,5120)),down=torch.ones((25,5120)),
               up=torch.arange(15*32*576,dtype=torch.int32).reshape(15,32,576))
        old={(0,k):torch.zeros_like(t) for k,t in v.items()}
        t=torch.ones(2048+30*5120).view(torch.int32)
        t[:96*16].view(96,16)[:,1:]=ids[:,:3].reshape(1,15)
        for row in range(4):
            offset=1536+128*row
            col=128*(row%2)
            x=v["up"][6+row//2,2]
            t[offset:offset+64]=x[col:col+64]
            t[offset+64:offset+128]=x[256+col:320+col]
        t[1536]=0
        info=witness(NS(trace=[t],lib=NS(_name="obsup.so")),0,v,old)
        self.assertEqual([w["diff"] for w in info["up"]],[1,0,0,0])
        self.assertEqual(info["up"][0]["prior"],1)

    def test_only_named_stage_gets_donor(self):
        items={(i,"ids"):torch.full((5,8),i) for i in range(3)}
        saved=clone(items)
        donor={k:t+10 for k,t in saved.items()}
        restore(items,saved,donor,{(1,"ids")})
        self.assertEqual([int(t[0,0]) for t in items.values()],[0,11,2])
        self.assertTrue(np.array_equal(raw(saved[(1,"ids")]),np.ones((5,8))))
