"""Turn the archived multibatch counterexamples into a read-only HybridRSI review."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from hybridrsi.campaign import plan
from check_scale import ROOT, audit_screen, events, references


def review(upstream):
    ref,_ = references()
    rows = audit_screen(events("scale-screen"),ref)
    artifact = ROOT/"ds41-scale-screen.jsonl.gz"
    fingerprint = sha256(artifact.read_bytes()).hexdigest()
    issues = defaultdict(list)
    for row in rows:
        if row["kernel"]=="auto":
            continue
        if not row["packets_match"] or not row["output_b8"]:
            issues[row["kernel"]].append([row["case"],row["batch"]])
    candidates = [
        dict(name=key,hypothesis="Verify per-packet parity before considering speed.",
             observations=[dict(issue="quality",cases=cases,file=artifact.name,sha256=fingerprint)])
        for key,cases in sorted(issues.items())]
    spec = dict(scenario=dict(model="DeepSeek-V4.1-Flash-1017",device="Ascend950DT",topology="TP8",
                              timing="16-step-resident-screen",batches=[2,4,8]),
                topics=["scaling"],candidates=candidates)
    return plan(spec,base=ROOT,upstream=upstream,waiting=True)


if __name__=="__main__":
    print(json.dumps(review(Path("../upstream")),ensure_ascii=False,indent=2))
