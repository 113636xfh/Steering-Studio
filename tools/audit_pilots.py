"""Audit the recorded pilot outputs and file digests without an E5 connection."""
from collections import Counter
from pathlib import Path
import hashlib
import json

root=Path(__file__).resolve().parents[1]
logs=root/"logs/steering"
pilots=root/"artifacts/steering/pilots"
def records(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.startswith("{")]
def verify(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,path

for row in json.loads((root/"archive/manifest.json").read_text()):
    verify(root/row["path"],row["sha256"])
for group in json.loads((pilots/"pilot_manifest.json").read_text()).values():
    for entry in group: verify(pilots/entry["file"],entry["sha256"])
results={p.stem:records(p) for p in (logs/"results").glob("*.jsonl")}
print(len(results),"configurations",sum(map(len,results.values())),"responses")
for key in ("ask","second","forced"):
    print(key,Counter((r["rank"],r["result"]) for r in records(logs/(key+".log"))))
for k in ("judge","judge2","judge3","judge4"):
    scores={}
    for r in records(logs/(k+".log")):
        scores.setdefault(tuple(r["labels"]),[]).append(r["score"])
    for labels,rows in scores.items():
        print(k,labels[1],len(rows),[round(sum(c)/len(c),2) for c in zip(*rows)])
print("JSON probe")
for label in ("EOriginal","ECompanion6","EHeavyLove6","ETsundere3","EBlueFish3","CRefusalControl5"):
    print(label,results[label][-1]["answer"][:55].replace("\n"," "))

