"""Condense the eight per-rank clock dumps. No absolute hardware ticks are exported."""
import argparse
import gzip
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from check_scale import events, require, write, ROOT

INDEX = (2,8,14,20,24,28,32,36)


def condense(file):
    layers = []
    with tarfile.open(file) as t:
        for name in sorted(t.getnames()):
            _,case,b,rank = Path(name).stem.split("-")
            b = int(b)
            with np.load(io.BytesIO(t.extractfile(name).read()), allow_pickle=False) as z:
                t0 = z["ticks"]
                inner = z["inner"]
                mhz = (t0[-1,-1]-t0[0,0])/z["us"]
            marker = np.median(np.diff(t0[:,:3],axis=1))
            regions = np.maximum(np.diff(t0[:,2:],axis=1)-marker,0)/mhz
            require(inner.shape==(24,2,40,b,8) and regions.shape==(24,82),"missing traces")
            for i in range(40):
                kind = "indexed" if i in INDEX else "engram" if i==1 else "normal"
                n = 1+2*i
                row = dict(case=case,batch=b,rank=int(rank),layer=i,kind=kind,
                           attn_us=regions[:,n].mean(),moe_us=regions[:,n+1].mean(),
                           experts=inner[:,1,i,:,7].mean())
                for j,op in enumerate(("normal","moe")):
                    raw = inner[:,j,i,:,:7]
                    delta = np.diff(raw,axis=-1)
                    active = j or kind=="normal"
                    if active:
                        require((raw>0).all() and (delta>=0).all(),"invalid device markers")
                    for k,part in enumerate(("front","compute","wait_local","publish","poll","finish")):
                        row[op+"_"+part+"_us"] = delta[:,:,k].mean()*b/mhz if active else 0.
                layers.append({k:round(float(v),6) if isinstance(v,np.floating) else v for k,v in row.items()})
    return layers


def audit(rows):
    groups = []
    for x in events("scale-profile"):
        if x["event"]!="clock_regions":
            continue
        case,b = x["case"],x["batch"]
        block = [r for r in rows if (r["case"],r["batch"])==(case,b)]
        for rank,m in enumerate(x["rank_metrics"]):
            subset = [r for r in block if r["rank"]==rank]
            require([r["layer"] for r in subset]==list(range(40)),"layer mismatch")
            for kind in ("moe","engram","normal","indexed"):
                v = sum(r["moe_us"] if kind=="moe" else r["attn_us"] for r in subset
                        if kind=="moe" or r["kind"]==kind)
                require(abs(v-m[kind])<.01,"layer timing mismatch")
        for i in range(40):
            subset = [r for r in block if r["layer"]==i]
            row = {k:subset[0][k] for k in ("case","batch","layer","kind")}
            for k in subset[0]:
                if k.endswith("_us") or k=="experts":
                    row[k] = sum(r[k] for r in subset)/8
            groups.append(row)
    require(len(rows)==2880 and len(groups)==360,"layer matrix incomplete")
    return groups


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tar", help="optional tar archive containing fused-*.npz at root")
    archive = p.parse_args().tar
    if archive:
        rows = condense(archive)
        audit(rows)
        raw = "".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode()
        (ROOT/"ds41-scale-ranks.jsonl.gz").write_bytes(gzip.compress(raw,mtime=0))
    write("scale-layers",audit(events("scale-ranks")))
