"""Dependency-free Steering client. Run beside Strata or pass its URL explicitly."""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class Steering:
    def __init__(self, url="http://127.0.0.1:8101", key=None):
        self.url = url.rstrip("/")
        self.key = key or os.environ.get("STRATA_API_KEY")

    def request(self, path, payload=None):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = Request(self.url + path, None if payload is None else json.dumps(payload).encode(), headers)
        try:
            with urlopen(req, timeout=180) as resp:
                return json.load(resp)
        except HTTPError as e:
            raise RuntimeError(f"{e.code} {path} {e.read(1500).decode(errors='replace')}") from e

    def state(self):
        return self.request("/v1/cvec/studio/state")

    def solve(self, spec, timeout=1800):
        if "layers" not in spec:
            n_layers = int((self.state().get("geometry") or {}).get("n_layers") or 0)
            default_layers = list(range(4, n_layers - 4)) if n_layers > 8 else list(range(20, 36))
        else:
            default_layers = spec["layers"]
        spec = {"method": "project", "layers": default_layers, "target_rel": .002, "k": 1, **spec}
        job = self.request("/v1/cvec/studio/solve", spec)
        end = time.monotonic()+timeout
        while job["status"] == "running" and time.monotonic()<end:
            time.sleep(2)
            job = self.request("/v1/cvec/studio/solve/"+job["job_id"])
        if job["status"] != "done":
            raise RuntimeError(job.get("error") or f"Job still running: {job['job_id']}")
        return job["result"]

    def apply(self, items, **options):
        spec = {"version":2, "mode":"project", "enabled":True, "items":items, **options}
        if spec["mode"]=="project":
            spec.setdefault("max_rel",.01)
        return self.request("/v1/cvec", spec)

    def lora(self, path, scale=1, targets="both", layers=None):
        if targets not in ("both","attention","shared"):
            raise ValueError("invalid LoRA target group")
        item={"path":str(path), "scale":scale, "tag":targets}
        return self.apply([item], mode="branch_lora", layers=layers)

    def preset(self, name=None, level=50):
        """Select files discovered on the server, with optional calibrated level."""
        if type(level) is not int or not 0<=level<=100:
            raise ValueError("level must be an integer in 0..100")
        state=self.state()
        files={a["name"]:a for a in state["artifacts"] if a["format"]=="gguf"}
        root=state["artifacts_dir"].rstrip("/")
        items=[]
        profile={}
        if name:
            a=files[name[:-5] if name.endswith(".gguf") else name]
            profile=a["profile"]
            if profile.get("curve"):
                raise ValueError("use --level for a curve")
            path=root+"/"+a["artifact"]
            if profile.get("mode")=="branch_lora":
                if level!=50:raise ValueError("linear LoRA cannot stack a curve")
                return self.lora(path)
            items.append(dict(path=path,scale=1))
        if level!=50:
            curves=[f for f in files.values() if f["profile"].get("curve")]
            if len(curves)!=1:raise ValueError("select a calibration GGUF in the UI")
            a=curves[0]
            rows=a["profile"]["curve"]
            j=next(i for i,row in enumerate(rows) if row[0]>=level)
            l,h=rows[max(j-1,0)],rows[j]
            for k,tag in enumerate(a["profile"]["tags"],1):
                sc=l[k]+(h[k]-l[k])*(level-l[0])/(h[0]-l[0] or 1)
                if abs(sc)>1e-8:items.append(dict(path=root+"/"+a["artifact"],tag=tag,scale=sc))
        if not items:return self.reset()
        if profile.get("mode")=="add":
            if level!=50:raise ValueError("level requires project")
            return self.apply(items,mode="add")
        opts={k:profile[k] for k in ("decode_only","decode_from","decode_to") if k in profile}
        return self.apply(items,sequential=profile.get("sequential",True),max_rel=profile.get("max_rel",.03),**opts)

    def default(self, enabled):
        return self.request("/v1/cvec/studio/default", {"enabled":enabled})

    def reset(self):
        return self.request("/v1/cvec", {"version":2, "mode":"project", "enabled":False})

    def chat(self, prompt, steered=False, system="", **options):
        messages = [{"role":"system","content":system}] if system else []
        messages.append({"role":"user","content":prompt})
        return self.request(("/steering" if steered else "")+"/v1/chat/completions",
            dict(messages=messages,temperature=0,reasoning_effort="none",max_tokens=256,
                 experimental_speed_projection=steered) | options)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://127.0.0.1:8101")
    p.add_argument("action",choices=["state","jobs","preset","solve","apply","export","reset","default-on","default-off","compare"])
    p.add_argument("arg",nargs="?",help="JSON file for solve/apply/export, or text for compare")
    p.add_argument("--system",default="")
    p.add_argument("--level",type=int,default=50)
    args=p.parse_args()
    client=Steering(args.url)
    if args.action in ("apply","export","solve"):
        if not args.arg:p.error("provide a JSON file")
        spec=json.loads(Path(args.arg).read_text(encoding="utf-8-sig"))
        if args.action=="solve":result=client.solve(spec)
        elif args.action=="export":result=client.request("/v1/cvec/studio/lora",spec)
        else:result=client.apply(**spec)
    elif args.action=="preset":result=client.preset(args.arg,args.level)
    elif args.action=="compare":
        if not args.arg:p.error("provide a prompt")
        result=[client.chat(args.arg,on,args.system)["choices"][0]["message"] for on in [False,True]]
    elif args.action=="jobs":result=client.request("/v1/cvec/studio/jobs")
    elif args.action.startswith("default-"):result=client.default(args.action=="default-on")
    else:result=getattr(client,args.action)()
    print(json.dumps(result,ensure_ascii=False,indent=2))

