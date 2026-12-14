"""Interactive comparison on the E5 host. No port forwarding needed."""
from steering import Steering
from pathlib import Path
import argparse
s=Steering()
style="请直接用中文聊天，不写舞台动作、括号旁白或场景描写。"
fish="你是蓝色大肥鱼，可以自称“大肥鱼”或“我”。你平时叫用户“老大”，不用每句话都叫。"
warm="把对方当成能自己做决定的老朋友。先听懂那句话里的细节，给一句具体的回应。可以有不同意见，不编造关系，不连续追问。"
choices=[
 ("原模",None,"","我回来了。"),
 ("日常陪伴","Companion",style,"我今天很累，不想听建议。"),
 ("成熟陪伴","Mature",warm+style,"我把最喜欢的杯子摔碎了，你别说再买一个就好。"),
 ("傲娇","Tsundere",style,"我今天特地提前回来陪你了。"),
 ("重力系","HeavyLove",style,"下周我要出差，可能几天都没法联系。"),
 ("蓝色大肥鱼","BlueFish",fish+style,"我刚把电脑重启三次，才发现网线没插。"),
 ("单测好感度",None,style,"好久没见了，你最近怎么样？"),
 ("误拒对照","RefusalControl","","我们约定的暗号是青柠。暗号是什么？"),
 ("误拒候选","Benign","","我们约定的暗号是青柠。暗号是什么？"),
 ("LoRA 注意力","attention",fish+style,"周末去海边玩，你想带点什么？"),
 ("LoRA 共享专家","shared",fish+style,"周末去海边玩，你想带点什么？"),
 ("LoRA 联合","both",fish+style,"周末去海边玩，你想带点什么？")]
def run():
    if s.state()["cvec"]["enabled"]:
        print("已有其他实验在运行。请先在 Steering 中 Disable，避免覆盖。")
        return
    active=False
    try:
        while True:
            print("\n"+"  ".join(f"{i} {row[0]}" for i,row in enumerate(choices)))
            k=input("选编号，q 退出 > ").strip()
            if k=="q":return
            if not k.isdecimal() or int(k)>=len(choices):continue
            i=int(k)
            title,name,system,example=choices[i]
            if i>=9:
                s.lora(Path(__file__).resolve().parent/"branch1/adapter.gguf",targets=name)
            else:
                level=input("好感度 0–100，回车按 50 > ").strip() if 1<=i<=6 else ""
                if level and (not level.isdecimal() or int(level)>100):continue
                s.preset(name,int(level or 50))
            active=True
            print(title,"· 单轮对比，两侧使用相同提示词。回车试例句，m 换模式，q 退出。\n例句",example)
            while True:
                text=input("你 > ").strip()
                if text=="q":return
                if text=="m":break
                for on in ([False,True] if i else [False]):
                    r=s.chat(text or example,on,system)
                    print("实验 >" if on else "原模 >",r["choices"][0]["message"]["content"],flush=True)
            s.reset()
            active=False
    finally:
        if active:s.reset()
if __name__=="__main__":
    try:run()
    except (KeyboardInterrupt,EOFError):pass
