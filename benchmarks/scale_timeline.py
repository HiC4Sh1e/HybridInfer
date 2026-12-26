"""Render all short and long service requests with HybridRSI's offline timeline."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from hybridrsi.timeline import report
from check_scale import events, references, delivery


def requests(data, ref, previous):
    outputs = {}
    serial = 0
    for x in data:
        if x["event"]=="scale_install":
            lengths, inputs = x["lengths"], x["inputs"]
        if x["event"]!="scale_request":
            continue
        serial += 1
        case,limit = x["case"],x["limit"]
        rows = []
        for j,digest in enumerate(x["output"]):
            gold = ref[inputs[j]] if limit in (64,1024) else (
                previous[x["batch"]][j] if case=="mixed" else outputs.setdefault((case,j),digest))
            p = {name:(ts,n) for name,k,n,ts in x["prefill"] if k==j}
            meta = delivery(x,j)
            packets = meta["packets"]
            rows.append(dict(slot=j,length=lengths[j],hit=x["hits"][j],tokens=limit,
                             begin=p["begin"][0],chunks=[p["chunk"]],ready=p["ready"][0],
                             first=x["first"][j],last=packets[-1][0],packets=packets,
                             draft_width=meta["draft_width"],kept=meta["kept"],
                             input_digest=inputs[j],output_digest=digest,reference_digest=gold,
                             errors=int(digest!=gold)))
        yield dict(event="timeline",serial=serial,phase=x["phase"],rep=x["rep"],arm=x["arm"],
                   plan=x["plan"],case=case+("-32K" if limit==32768 else f"-{limit}"),
                   begin=x["begin"],end=x["end"],rows=rows,bad_ranks=x["bad_ranks"])
    yield dict(event="timeline_complete",trials=serial)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--short", action="store_true",help="use the independent factory check")
    args = parser.parse_args()
    with TemporaryDirectory() as td:
        def materialize(name):
            source = Path(td)/(name+".jsonl")
            with source.open("w",encoding="utf-8") as f:
                for row in requests(events(name),*references()):
                    f.write(json.dumps(row)+"\n")
            return source
        source = materialize("scale-check" if args.short else "scale")
        title = "统一工厂 · 短输出回归" if args.short else "HybridInfer TP8 解码 · 短输出与 32K 输出"
        print(report(source,args.output,title=title,baseline="stock",extra=materialize("scale-b1")))
