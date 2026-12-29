"""Fail closed on damaged CP8 pilot, trigger, or measurement evidence."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(find_spec("hybridrsi"),"HybridRSI needed for paired checks")
class CP8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import ds41_cp8_report as report
        cls.m=report

    def shadow(self):
        pos=524288+1024
        c=[sum((pos+1+r)//a for r in range(6)) for a in (2,2,2,1)]
        return dict(length=524288,mode="l20",tag="pilot",position=pos,
                    source_counts=c,source_errors=[0]*4,paths=[0,0,0,2,1,1,1,1],
                    different=[0]*12,path_error=False,clock_error=False,rank_consensus=True,
                    consumer_codes=393108,ok=True)

    def test_shadow(self):
        r=self.shadow()
        self.m.check_shadow(r)
        for err in (dict(position=r["position"]+1),dict(path_error=True),dict(clock_error=True),
                    dict(paths=[2,2,2,2,1,1,1,1]),dict(rank_consensus=False),
                    dict(source_counts=[0]*4),dict(different=[0]*11+[1]),dict(tail_differences=1),
                    dict(source_errors=[0,1,0,0])):
            with self.assertRaises(ValueError):
                self.m.check_shadow({**r,**err})

    def test_masked_source_difference(self):
        from benchmarks.ds41_cp8 import source_diff
        a=[np.arange(17) for _ in range(4)]
        b=[x.copy() for x in a]
        b[3][9]=32768
        errors,counts,first=source_diff(a,b)
        self.assertEqual(errors,[0,0,0,1])
        self.assertEqual(counts,[17]*4)
        self.assertEqual(first[3],[9,9,32768])

    def test_rank_local_clock(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=np.broadcast_to(np.array([0,1000,4000,8000]),(16,8,64,4)).copy()
            for i in range(8):
                x=a+100000*i
                f=root/f"cp-524288-l20-pilot-{i}.npz"
                np.savez_compressed(f,baseline=x,candidate=x,exchange=x[:,:,:,2]+1500)
            table=self.m.stage(root,self.shadow())
            self.assertEqual(table[3]["exchange"],1.5)
            self.assertEqual(table[3]["select"],2.5)
            self.assertEqual(table[3]["slowest_baseline_us"],8.)
            np.savez_compressed(f,baseline=x,candidate=x,exchange=x[:,:,:,2]+5000)
            with self.assertRaises(ValueError):
                self.m.stage(root,self.shadow())

    def test_reject_changed_acceptance(self):
        if __package__:
            from .test_ds41_cold_report import Report
        else:
            from test_ds41_cold_report import Report
        Report.setUpClass()
        make=Report().request
        prefix=dict(event="prefix",length=6144,prompt="a"*64,reference=self.m.GOLD,prefix_pos=7040)
        ref=dict(make(arm="shared"),event="trial",suffix=128)
        rows=[prefix,ref]
        for i in range(9):
            for arm in (("all","shared") if i in (2,3,6,7) else ("shared","all")):
                rows.append(dict(make(arm=arm,rep=i),trajectory=True))
        report=self.m.paired(rows,6144,"matrix")
        self.assertFalse(report["decision"]["passed"])
        rows[-1]=dict(make(arm="all",rep=8,reject=4),trajectory=True)
        with self.assertRaisesRegex(ValueError,"acceptance"):
            self.m.paired(rows,6144,"matrix")

    def test_paired_restart_bootstrap(self):
        runs=[]
        for j in range(3):
            runs.append([dict(event="request",length=262144,mode=arm,phase="measure",
                              group="matrix",rep=i,tpot_ms=(100+j+i)*(1 if arm=="shared" else .98))
                         for i in range(1,9) for arm in ("shared","all")])
        gate=self.m.stratified(runs,262144)
        np.testing.assert_allclose(gate["paired_ci95"],[.02,.02])
        with self.assertRaises(ValueError):
            self.m.stratified(runs[:2],262144)

    def test_long_delivery(self):
        pos=262144+1024
        left=32767
        trace=[]
        packets=[[640,1]]
        while left:
            k=min(6,left)
            trace.append([pos,5,k])
            packets.append([packets[-1][0]+3,k])
            left-=k
            pos+=6
        count=len(trace)
        x=dict(length=262144,tokens=32768,hits=262016,mode="shared",ok=True,match={"ok":True},
               decode_rounds=count,first_difference=None,itl_estimated=False,ttft_ms=640,
               tpot_ms=count*3/32767,itl_ms=3,packets=packets,
               output_digest=self.m.digest(self.m.repeat_reference(32768)),
               speculative_decoding=dict(rounds=trace,draft_tokens=count*5,accepted_tokens=count*5,
                                         draft_acceptance_rate=1.))
        self.assertEqual(self.m.long_delivery(x)["rounds"],5462)
        x["speculative_decoding"]["rounds"][50][0]+=1
        with self.assertRaisesRegex(ValueError,"long trace"):
            self.m.long_delivery(x)
