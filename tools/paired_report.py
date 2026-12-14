"""Pairwise scores, paired prompt cluster bootstrap and generation metrics."""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import mean,median
import json,random
root=Path(__file__).resolve().parents[1]/"logs/steering"
def read(f):
    return [json.loads(l) for l in (root/f).read_text(encoding="utf-8").splitlines() if l.startswith("{")]
def outputs(name):
    return read("results/"+name+".jsonl")
def interval(d):
    r=random.Random(197)
    keys=list(d)
    values=sorted(mean(mean(d[k]) for k in r.choices(keys,k=len(keys))) for _ in range(2000))
    return [round(values[i],3) for i in (49,1949)]
def summary(file):
    groups=defaultdict(list)
    for item in read(file):
        groups[tuple(item["labels"])].append(item)
    for labels,items in groups.items():
        print(labels,len(items))
        assert len(set(x["ix"] for x in items))==len(items)
        base=outputs(labels[0])
        for j,name in enumerate(labels):
            rows=outputs(name)
            assert [(x["prompt"],x.get("seed")) for x in rows]==[(x["prompt"],x.get("seed")) for x in base]
            scores=[x["score"][j] for x in items]
            d=defaultdict(list)
            for x in items:
                d[base[x["ix"]]["prompt"]].append(x["score"][j]-x["score"][0])
            diffs=sum(d.values(),[])
            print(name,round(mean(scores),3),[sum((z>0)-(z<0)==k for z in diffs) for k in (1,0,-1)],
                  interval(d),sum("老大" in x["answer"] for x in rows),sum(x["finish"]=="length" for x in rows),
                  round(median(x["timings"]["predicted_per_second"] for x in rows),1))
for f in ["paired_judge.log","refine-judge.log","mature-judge.log"]:
    if (root/f).exists():summary(f)
if (root/"refine.log").exists():
    print(Counter((r["rank"],r["result"],r["finish"],tuple(r["names"])) for r in read("refine.log")))

