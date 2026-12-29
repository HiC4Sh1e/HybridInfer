"""Offline audit tests for B1 six-token verification."""
import unittest
from importlib.util import find_spec

@unittest.skipUnless(find_spec("hybridrsi"),"HybridRSI needed for paired checks")
class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import ds41_cold_report
        cls.r=ds41_cold_report

    def request(self,n=6144,rep=0,arm="local",reject=None):
        cursor=self.r.BASE+n
        packets=[[150.,1]]
        rounds=[]
        left=1023
        while left:
            a=4 if len(rounds)==reject else 5
            k=min(left,1+a)
            packets.append([packets[-1][0]+3,k])
            rounds.append([cursor,a,k])
            cursor+=1+a
            left-=k
        total=sum(x[1] for x in rounds)
        spec=dict(rounds=rounds,draft_tokens=5*len(rounds),accepted_tokens=total,
                  draft_acceptance_rate=total/(5*len(rounds)))
        return dict(ok=True,event="request",group="matrix",tokens=1024,hits=n-128,length=n,
                    rep=rep,mode=arm,phase="measure" if rep else "warmup",packets=packets,
                    itl_ms=3.,itl_p95_ms=3.,ttft_ms=150.,decode_rounds=len(rounds),itl_estimated=False,
                    tpot_ms=3*len(rounds)/1023,hit_rate=(n-128)/n,
                    speculative_decoding=spec,output_digest=self.r.GOLD)
    def rows(self):
        data=[dict(event="prefix",length=6144,prompt="a"*64,reference=self.r.GOLD)]
        for i in range(9):
            for m in (("shared","local") if i in (2,3,6,7) else ("local","shared")):
                data.append(self.request(rep=i,arm=m))
        return data

    def test_final_packet_is_truncated(self):
        self.assertEqual(self.r.delivery(self.request(),6144),(513,855,853,171))

    def test_balanced_no_gain(self):
        metrics,gate=self.r.paired(self.rows(),6144)
        self.assertEqual([x["count"] for x in metrics],[8,8])
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["order"],[0,1,1,0,0,1,1,0])

    def test_identical_tokens_and_length_are_insufficient(self):
        rows=self.rows()
        rows[1]=self.request(reject=5)
        with self.assertRaisesRegex(ValueError,"different acceptance"):
            self.r.paired(rows,6144)

    def test_reject_bad_p95_and_missing_trial(self):
        row=self.request()
        row["itl_p95_ms"]=2.
        with self.assertRaisesRegex(ValueError,"P95"):
            self.r.delivery(row,6144)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            self.r.paired(self.rows()[:-1],6144)

    def test_no_publish_after_fault(self):
        run=[dict(event="loaded",task="matrix",tokens=1024,gate=65536,graphs=2,ranks=8,policy="none"),
             dict(event="local_first_shadow",ok=False),dict(event="finished",ok=True)]
        with self.assertRaisesRegex(ValueError,"shadow"):
            self.r.report(run)

    def test_fresh_process_coverage(self):
        from copy import deepcopy
        events=[dict(event="loaded",task="confirm",policy="none",source="test",capacity=526848,
                     gate=65536,graphs=2,tokens=1024,ranks=8),
                dict(event="seed_audit",bytes_per_rank=7321632,fields={str(i):"v" for i in range(63)}),
                dict(event="detail",length=524288,tag="long_to_short",ok=True)]
        for n in [524288,*self.r.LENGTHS[:-1]]:
            for suffix in (128,119,93):
                r=self.request(n)
                r.update(suffix=suffix,prompt="key",event="trial")
                for rnd in r["speculative_decoding"]["rounds"]:
                    rnd[0]+=suffix-128
                events.append(r)
            events.extend((dict(event="local_gate",length=n,ok=True),
                           dict(event="detail",length=n,tag="order",ok=True)))
        events.append(dict(event="finished",ok=True))
        other=deepcopy(events)
        other[0]["task"]="matrix"
        self.assertEqual(len(self.r.compare_starts(events,other)["trials"]),18)
        other[1]["fields"]["1"]="y"
        self.assertEqual(self.r.compare_starts(events,other)["seed_changes"],["1"])
        new=deepcopy(events)
        new[1]=dict(event="kernel_audit",bytes=0,tensors=0,fused=True,lib="0"*64,backbone="1"*64,
                    verified_ranks=8,policy="auto",version=1)
        for bad in (dict(version=0),dict(verified_ranks=7),dict(policy="1")):
            with self.assertRaisesRegex(ValueError,"unverified kernel policy"):
                self.r.check_kernel(new[1]|bad)
        nxt=deepcopy(new)
        nxt[0]["task"]="matrix"
        self.assertEqual(self.r.compare_starts(new,nxt)["restore_bytes"],0)
        with self.assertRaisesRegex(ValueError,"kernel audit"):
            self.r.compare_starts(events,nxt)
        nxt[1]["lib"]="2"*64
        with self.assertRaisesRegex(ValueError,"different kernel"):
            self.r.compare_starts(new,nxt)
        nxt[1]["bytes"]=7321632
        with self.assertRaisesRegex(ValueError,"unexpected restore"):
            self.r.compare_starts(new,nxt)
        other[3]["output_digest"]="different"
        with self.assertRaisesRegex(ValueError,"output mismatch"):
            self.r.compare_starts(events,other)
        other[3]=dict(self.request(524288,reject=4),suffix=128,prompt="key",event="trial")
        with self.assertRaisesRegex(ValueError,"round mismatch"):
            self.r.compare_starts(events,other)
