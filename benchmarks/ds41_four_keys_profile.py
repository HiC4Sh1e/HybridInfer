"""Offline TP8 reduction after msprof --export on each completed profile."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .ds41_device import reduce_rank
else:
    from ds41_device import reduce_rank

MARKER = "ag_fused_verifier_seed_mte_k"
TASKS = {"ag_fused_je_draft_chain_mx4direct_kernel", "ag_fused_draft_tail_input_mte_k",
         "ag_fused_target_40l_mx4direct_kernel", MARKER}


def reduce_folder(root):
    rows = [json.loads(line) for line in (root/"results.jsonl").read_text().splitlines()]
    if rows[-1]["event"] != "completed":
        raise ValueError("require a complete run")
    runs = []
    for item in rows:
        if item["event"] != "device_trace":
            continue
        mode, n = item["mode"], item["length"]
        if item["ranks"] != 8 or not item["ok"] or item["tokens"]<1024:
            raise ValueError("unexpected trace header")
        steps = len(item["speculative_decoding"]["rounds"])
        ranks = []
        for i in range(8):
            f, = (root/mode/f"device-{n}"/f"rank-{i}").rglob("op_summary*.csv")
            with f.open(encoding="utf-8-sig",newline="") as data:
                x=reduce_rank(csv.DictReader(data),steps,steady=True,marker=MARKER)
            if x["steady_calls"] != {task:1. for task in TASKS}:
                raise ValueError(f"unexpected steady kernel count in rank {i}")
            ranks.append(x)
        row=dict(length=n, mode=mode, rounds=steps, rank_data=ranks)
        for k,v in ranks[0].items():
            if isinstance(v,list):
                row[k]=[round(mean(a),3) for a in zip(*(q[k] for q in ranks),strict=True)]
            elif isinstance(v,dict):
                keys=set().union(*(z[k] for z in ranks))
                row[k]={key:round(mean(t[k].get(key,0) for t in ranks),3) for key in sorted(keys)}
            else:
                row[k]=round(mean(t[k] for t in ranks),3)
        runs.append(row)
    if not runs:
        raise ValueError("missing device traces")
    return runs


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    print(json.dumps(reduce_folder(parser.parse_args().capture),sort_keys=True))
