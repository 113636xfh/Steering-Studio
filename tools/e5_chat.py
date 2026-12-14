"""Run a plain chat request on the E5 assistant or isolated Steering instance."""
import argparse
import json
import sys
import urllib.request

def chat(prompt, port, limit):
    body = dict(model="qwen4-35b-a3b-ud-q4_k_xl", messages=[dict(role="user",content=prompt)],
                temperature=0, max_tokens=limit,reasoning_effort="none")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.load(response)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, choices=[8100,8101], required=True)
    parser.add_argument("--limit", type=int, default=512)
    args = parser.parse_args()
    result = chat(sys.stdin.read().strip(),args.port,args.limit)
    print(json.dumps(result,ensure_ascii=False))
