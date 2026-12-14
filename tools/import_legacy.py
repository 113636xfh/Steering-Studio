from pathlib import Path
import hashlib, json, shutil
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for folder,label in [("cvec_qwen4/2026-12-11","qwen4"),("Flash-Emotion-CVec","flash")]:
    root=Path("..")/folder
    assert root.is_dir()
    for f in sorted(root.rglob("*")):
        if ".git" in f.parts or not f.is_file(): continue
        rel=f.relative_to(root)
        dest=Path("datasets/emotion")/f.name if f.suffix==".jsonl" else Path("archive")/label/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists(): shutil.copy2(f,dest)
        if digest(f)!=digest(dest): raise ValueError(str(dest))
        rows.append(dict(source=folder+"/"+rel.as_posix(),path=dest.as_posix(),sha256=digest(f)))
Path("archive/manifest.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
print(len(rows),len(set(r["path"] for r in rows)))
