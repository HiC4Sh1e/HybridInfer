"""Validate warm TP8 page-size controls. Use with check_page_replays.py and HybridRSI."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median
from math import isclose
import json

from hybridrsi.timeline import read_events
from check_page_replays import metrics, require, screen

CONFIGS = {"dense": 0, "p2": 2, "p16": 16, "private2": 2, "p2repeat": 2}
LENGTHS = (6144, 65536, 524288)
SIZES = (1,2,4,8)


def check(events, references):
    setups = [x for x in events if x["event"]=="sweep_setup"]
    require(len(setups)==1 and events[-1]["event"]=="sweep_complete", "incomplete sweep")
    setup = setups[0]
    n, steps = setup["repeats"], setup["steps"]
    tokens, = {r.get("tokens",64) for r in events if r["event"]=="sweep_request"}
    require(tokens in (64,1024), "unexpected request token count")
    require(n>=3 and steps>=2 and [(k,p) for k,p,_ in setup["configs"]]==list(CONFIGS.items()),
            "unexpected page matrix")
    sizes = {r["tokens"] for x in references if x.get("phase")=="reference" for r in x["rows"]}
    require(sizes == {tokens}, "timeline and sweep output lengths differ")
    historic = {(r["length"],r["sequence"]): (r["input_digest"],r["output_digest"])
                for x in references if x.get("phase")=="reference" for r in x["rows"]}
    require(len(historic)==48, "need independent reference digests")
    requests, runs = defaultdict(list), defaultdict(list)
    installs, ends, packets = {}, {}, {}
    errors = []
    for t in events:
        name = t["event"]
        if not name.startswith("sweep_") or name in ("sweep_setup","sweep_complete"):
            continue
        key = t["kind"],t["length"]
        if name == "sweep_install":
            require(key not in installs, "duplicate installation")
            installs[key] = t
        elif name == "sweep_end":
            require(key not in ends, "duplicate ending")
            ends[key] = t
        elif name == "sweep_request":
            b = t["batch"]
            require(t["begin"]<t["first"]<t["last"]<=t["end"]
                    and t["packets"]==sorted(t["packets"]) and t["last"]==t["packets"][-1]
                    and t["packets"][0]>=t["first"], "invalid request time")
            if t["bad_ranks"] or list(zip(t["input_digest"],t["output_digest"],strict=True))!=[
                    historic[key[1],j] for j in range(b)]:
                errors.append([*key,b,t["rep"],"output"])
            requests[key].append(t)
        elif name == "sweep_replay":
            b = t["batch"]
            pk = t["committed"]
            require(len(pk)==len(t["intervals"])==steps==t["steps"]
                    and all(len(q)==b and all(1<=a<=6 for a in q) for q in pk)
                    and sum(map(sum,pk))==t["tokens"] and isclose(sum(t["intervals"]),t["ms"]),
                    "invalid packet accounting")
            if t["bad_ranks"] or packets.setdefault((key[1],b),t["digest"])!=t["digest"]:
                errors.append([*key,b,t["rep"],t["path"]])
            runs[key+(b,)].append(t)
        else:
            raise ValueError("unknown sweep event")
    expected = [(k,length) for k in CONFIGS for length in LENGTHS]
    require(list(installs)==list(ends)==list(requests)==expected, "incomplete sequence")
    require(set(runs)=={t+(b,) for t in expected for b in SIZES}, "missing replay group")
    result, gates = [], []
    for key in expected:
        kind,length = key
        kv = installs[key]["kv"]
        if CONFIGS[kind]:
            require(kv["page_bytes"]==(CONFIGS[kind]<<20) and
                    kv["physical_pages"]+kv["aliases"]==kv["mapped_pages"]
                    and kv["physical_bytes"]==kv["physical_pages"]*kv["page_bytes"]
                    and (kind!="private2" or not kv["aliases"]), "page identity changed")
        require(kv==ends[key]["kv"], "new mapping during warm replay")
        warm,*live = requests[key]
        require(warm["batch"]==8 and warm["phase"]=="warmup" and not warm["rep"]
                and [(t["phase"],t["batch"],t["rep"]) for t in live]==[
                    ("measure",1,i+1) for i in range(n)], "invalid request order")
        for b in SIZES:
            rv = runs[key+(b,)]
            require(len(rv)==(n+1)*2 and all(r["phase"]=="warmup" and r["rep"]==0 for r in rv[:2])
                    and [r["path"] for r in rv[:2]]==["base","tuned"], "missing plan warmup")
            require(installs[key]["end"]<=warm["begin"]<=warm["end"]<=rv[0]["begin"]
                    and rv[-1]["end"]<=live[0]["begin"]<=live[-1]["end"]<=ends[key]["end"],
                    "trial ordering changed")
            inputs = [dict(length=length, hits=length-128,input_digest=h)
                      for h in warm["input_digest"][:b]]
            trial = dict(case=str(length), rows=inputs, errors=0,bad_ranks=warm["bad_ranks"],
                         bad_states=0)
            pairs = []
            for j in range(n):
                a,c = rv[2+2*j:4+2*j]
                require(a["phase"]==c["phase"]=="measure" and a["rep"]==c["rep"]==j+1 and
                        a["end"]<=c["begin"] and [a["path"],c["path"]]==["base","tuned"][::1 if not j%2 else -1],
                        "expected alternating measurements")
                pair = [dict(metrics(trial,t),rep=j,order=i) for i,t in enumerate((a,c))]
                pairs.append(pair[::1 if not j%2 else -1])
            gate = screen(pairs,True)
            gates.append(dict(kind=kind,length=length,batch=b,result=gate))
            row = dict(kind=kind,length=length,batch=b,rep=n,steps=steps,
                       physical_mib=kv["physical_bytes"]/2**20, aliases=kv.get("aliases",0),
                       install_ms=installs[key]["end"]-installs[key]["begin"])
            if b==1:
                row.update(output_tokens=tokens, ttft_ms=mean(t["first"]-t["begin"] for t in live),
                           request_tpot=mean((t["last"]-t["first"])/(tokens-1) for t in live),
                           request_tps=mean(tokens*1000/(t["end"]-t["begin"]) for t in live))
            for j,path in enumerate(("base","tuned")):
                selected = [r for r in rv if r["path"]==path]
                require(len({r["plan"] for r in selected})==1 and
                        selected[0]["plan"]==runs["dense",length,b][j]["plan"], "index drift")
                values = [pair[j]["results"][0]["tpot_ms"] for pair in pairs]
                row[path] = mean(values)
                row[path+"_median"] = median(values)
                row[path+"_first_packet"] = selected[0]["intervals"][0]
                row[path+"_warm_packet"] = mean(r["intervals"][0] for r in selected[1:])
            row.update(index_gain=1-row["tuned"]/row["base"], screen=gate["passed"])
            result.append(row)
    for r in result:
        ref = next(t for t in result if t["kind"]=="dense" and
                   (r["length"],r["batch"])==(t["length"],t["batch"]))
        r["vs_dense_tuned"] = 1-r["tuned"]/ref["tuned"]
        r["vs_dense_base"] = 1-r["tuned"]/ref["base"]
    return dict(promotion=False,comparison=result,screen=gates,errors=errors)


def write(events,previous,dest):
    data = check(events,previous)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/"sweep.json").write_text(json.dumps(data,indent=2),encoding="utf8")
    rows = data["comparison"]
    with (dest/"sweep.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (dest/"sweep.svg").write_text(mean_timeline(rows),encoding="utf8")
    if data["errors"]:
        raise ValueError("prediction mismatch, inspect sweep.json")
    return data


def mean_timeline(rows):
    """The sweep observes the first and last returned tokens of measured B1 calls."""
    labels = dict(dense="连续", p2="共享 2 MiB", p16="共享 16 MiB",
                  private2="独占 2 MiB", p2repeat="共享 2 MiB 复测")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 855" '
           'font-family="Segoe UI,Microsoft YaHei,sans-serif" fill="#16364a" font-size="15">',
           '<rect width="1100" height="855" fill="#ffffff"/>',
           '<text x="22" y="35" font-size="22" font-weight="bold">B1 正式请求平均时间线</text>',
           '<text x="22" y="65">每次从提交开始，每档长度使用相同刻度。绿色为首 token 之前，紫色为解码。单位 ms。</text>']
    for i,n in enumerate(LENGTHS):
        y = i*250+106
        series = [r for r in rows if r["length"]==n and r["batch"]==1]
        longest = max(r["ttft_ms"]+(r.get("output_tokens",64)-1)*r["request_tpot"] for r in series)
        factor = 650/longest
        svg.append(f'<text x="22" y="{y}" font-size="19" font-weight="bold">{n//1024}K</text>')
        for x,name in ((175,"提交"),(851,"TTFT"),(930,"末 token"),(1020,"TPOT")):
            svg.append(f'<text x="{x}" y="{y}">{name}</text>')
        for j,r in enumerate(series):
            top = y+16+40*j
            first, tpot = r["ttft_ms"], r["request_tpot"]
            last = first+(r.get("output_tokens",64)-1)*tpot
            x = 175+factor*first
            svg.append(f'<rect x="175" y="{top}" width="{factor*first:.2f}" height="25" fill="#078779"/>')
            svg.append(f'<rect x="{x:.2f}" y="{top}" width="{factor*(last-first):.2f}" height="25" fill="#7665ac"/>')
            for left,value in ((22,labels[r["kind"]]),(851,f"{first:.2f}"),
                               (930,f"{last:.2f}"),(1020,f"{tpot:.4f}")):
                svg.append(f'<text x="{left}" y="{top+18}">{value}</text>')
    return "\n".join(svg+["</svg>"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("references")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(len(write(read_events(args.source),read_events(args.references),
                    args.destination)["comparison"]), "groups")
