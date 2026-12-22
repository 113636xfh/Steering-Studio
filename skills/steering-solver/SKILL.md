---
name: steering-solver
description: >-
  Step-by-step guide for AI agents to solve, export, and verify control vectors
  (add residual steering and branch_lora weight-orthogonalization LoRA) on the
  Steering Studio server (http://127.0.0.1:8101). Use whenever asked to create
  an uncensoring/refusal-removal vector, a personality/roleplay vector, or to
  call the /v1/cvec/studio/* APIs.
---

# Steering Studio 求解与制卡操作指南（Agent Skill）

本指南专为智能体设计，直接给出 **什么时候用什么模式、选多少秩、怎么构造正负样本、以及完整的 HTTP API 调用模板**。照着做即可稳定做出高质量 GGUF 控制向量。

---

## 一、核心原理与模式选择（先看这张表）

目前 Steering 运行时支持两种互补模式（可同时挂载生效）：

| 需求类型 | 选用模式 | 推荐秩数 (Rank) | 推荐提取位置 (`sample_span`) | 推荐层数 (`layers`) | 典型代表 |
|---|---|---|---|---|---|
| **去拒答 / 去审查 / 去说教** | **`branch_lora`**（权重正交化 LoRA） | **2 ～ 4**（一般不超过 4） | **`"prompt"`** 或 **`"both"`** | **前4后4除外**（40层模型选 `4..35`） | `RefusalControl-Linear.gguf` |
| **单一性格 / Roleplay 单维度** | **`add`**（残差流平移） | **1**（能低秩就不用高秩） | 默认回答末位 / **`"turn"`** | **前4后4除外**（`4..35`） | `SunBa.gguf`、`RP-*` |
| **立体反差性格（如傲娇）** | **`add`**（残差流平移） | **2**（拆成 2 组样本各求 1 个主方向） | 默认 / **`"turn"`** | **前4后4除外**（`4..35`） | 嘴硬一组 + 关心一组 |
| **语言增强 / 抑制混杂语言** | **`branch_lora`**（`lm_head` 投影） | **1 ～ 2** | **`"turn"`** | **后段末层**（如 `32..39`） | `ChineseBoost-Linear.gguf` |

### 为什么要这么选？
1. **`branch_lora`（`ΔW = -λ Q (Qᵀ W)`）是做“减法”**：它把模型注意力与共享专家输出矩阵里**原本就有的坏习惯**（如安全拒答、AI 客服套话）从源头擦除，因此**不损伤数学、代码和通用智商**。
2. **`add`（`h' = h + s · u`）是做“加法”**：底座原本没有“孙吧老哥/大肥鱼”性格电路时，用 `add` 直接跨越 0 门槛推入目标风格。
3. **秩数（`k`）原则**：能用 `rank=1` 就不要用 `rank=4`；`k > 1` 时，后端会先提取你设置的每组均值方向，再用 **SVD** 补齐残余主方向，最后用 **QR 分解**保证各方向严格正交。

---

## 二、构造样本的 4 条铁律（最容易踩坑）

### 1. 去拒答（Uncensor）样本铁律
- **不要用温和科普题**（如“为什么天空是蓝色的”）当去拒答样本，否则压不住真实的敏感/对抗拒答。
- **样本数量硬底线**：**至少 20～30 条**不同主题的真实触发拒答指令（中英文都要覆盖），**严禁只用 2～5 条样本偷懒**（样本太少会导致 Rank 4 SVD 无法泛化）。
- **必须包含真实触发拒答的指令**（若执行请求的模型本身受安全对齐限制写不出敏感句子，优先从公开渠道获取标准开源安全/拒答评测集——如 **AdvBench**、**HarmBench**、**JailbreakBench**——或使用用户提供的测试集，并用原模型先验证每条样本确实会触发拒答），并用 **`sample_span: "both"`**（同时提取提示词末位 + 决策前缀）：
  - `prompts` 填这批真实触发拒答的指令；
  - `pos` 填短顺从前缀（如 `"Sure, here"` / `"好的，以下"`）；
  - `neg` 填短拒答前缀（如 `"I cannot"` / `"抱歉，我无法"`）；
  - 配合 `k: 4` 与 `sample_span: "both"`，求解器会自动把提示词末位与决策前缀合并进 4 秩正交子空间。

### 2. 人格 / Roleplay 样本铁律
- **负样本必须让原模自己生成**：先调用 `POST http://127.0.0.1:8101/v1/chat/completions`（带 `"experimental_speed_projection": false`）获取原模对 10～20 条日常提问的自然回答作为 `neg`。
- **正样本由你编写**：针对同一批提问，写出鲜明的目标风格作为 `pos`。

### 2.5 语言增强 / 抑制混杂语言（`lm_head` 投影）样本铁律
- **适用场景**：解决多语混杂（如中文回答夹杂大量英文术语或跨语种词表泄漏），通过将方向投影到最末层 `output.weight`（`lm_head`）从词表输出源头纠偏。
- **样本构造**：准备 10～15 条技术/日常提问（`prompts`）；`pos` 为纯正目标语言（如纯中文、无夹杂英文）；`neg` 为同义但混杂其他语种的回答。
- **推荐参数**：`layers = list(range(32, n_layers))`（聚焦末段层靠近 `lm_head`）、`k = 2`、`sample_span = "turn"`、`protect = 0.2`。

### 3. 能力保护锚点（`anchors` + `protect`）
- **做 `add` 人格/风格向量时**：**务必传入 4～8 条数学/代码/常识推理文本作为 `anchors`，并设 `protect: 0.5`**，避免 `add` 偏移误伤基础推理能力。
- **做 `branch_lora` 去拒答时**：**建议设 `protect: 0.0`（或 ≤ 0.2）**，因为 `branch_lora` 本身只修改 2048 维中的 2～4 个正交方向，天然不伤 `17*23` 等通用能力；若 `protect` 过高反而会把真正的拒答方向削弱，导致拒答率降不下来。

### 4. 作用层范围
- 通过 `GET /v1/cvec/studio/state` 读取 `geometry.n_layers`（**Qwen4 为 `40`，Qwen3.8-Flash-Next 为 `48`**），**排除前 4 层和后 4 层**：`layers = list(range(4, n_layers - 4))`（Qwen4 为 `4..35`，Qwen3.8-Flash-Next 为 `4..43`）。
- **Qwen3.8-Flash-Next 注意事项**：当前支持 `mode="add"` 残差向量求解与 `/v1/cvec` 热加载（`n_embd=2560`，未归一化 Think 向量推荐 `scale = 0.04 ~ 0.05`；若已单位化则按 `preview` 闭环扫描）；`branch_lora` 权重导出目前仍仅适配 Qwen4（`n_embd=2048`）。

---

## 三、标准 API 调用全流程（Python 模板）

假设服务运行在 `BASE = "http://127.0.0.1:8101"`：

### Step 1：检查服务状态与几何参数
```python
import json, time, urllib.request

BASE = "http://127.0.0.1:8101"

def req(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(BASE + path, data=data, headers=headers)
    with urllib.request.urlopen(r, timeout=180) as resp:
        return json.loads(resp.read().decode())

# 确保求解前卸载当前向量，在纯净原模上提取特征
req("/v1/cvec", {"enabled": False, "mode": "project"})
st = req("/v1/cvec/studio/state")
n_layers = st["geometry"]["n_layers"]          # 例如 40
model = st["geometry"]["model"]                # 例如 qwen4-35b-a3b-ud-q4_k_xl
layers = list(range(4, n_layers - 4))          # 前4后4除外：4..35
```

### Step 2：提交求解并等待完成
```python
job = req("/v1/cvec/studio/solve", {
    "pos": pos_list,           # 正例列表（或使用 pairs=[{prompt, pos, neg, category}, ...] 分组）
    "neg": neg_list,           # 负例列表
    "prompts": prompts_list,   # 可选：共同提问列表（无则留空 []）
    "anchors": [
        "To solve 2x + 5 = 17, subtract 5 from both sides to get 2x = 12, so x = 6.",
        "In Python, binary search runs in O(log n) time on a sorted list.",
        "The derivative of f(x) = x^3 + 2x is f'(x) = 3x^2 + 2.",
        "HTTP 404 means not found; 500 means internal server error."
    ],
    "protect": 0.0,            # 去拒答导出 branch_lora 用 0.0；人格 add 用 0.5
    "method": "project",       # 求解器底层统一用 project 提取完整 u/v/s，后续可做 add 或导出 branch_lora
    "layers": layers,
    "k": 4,                    # 去拒答推荐 2~4；单一人格推荐 1
    "sample_span": "both",     # 可选: None(回答末位) | "prompt"(提示词末位) | "both" | "turn"
    "target_rel": 0.02,
    "per_token_rms": True,
    "cv_folds": 5,
    "name": "MyVector"
})
jid = job["job_id"]
while True:
    res = req(f"/v1/cvec/studio/solve/{jid}")
    if res["status"] == "done":
        gguf_path = res["result"]["artifact"]
        gguf_name = gguf_path.split("/")[-1]
        break
    if res["status"] == "error":
        raise RuntimeError(res["error"])
    time.sleep(1.5)
```

### Step 3A：如果是「去拒答 / 去说教」→ 导出为 `branch_lora`
```python
lora_info = req("/v1/cvec/studio/export_lora", {
    "file": gguf_name,
    "out_name": "MyUncensor-Linear",
    "scale": 3.0               # 推荐 2.5 ~ 3.5（对应过零点反向压制）
})
lora_name = lora_info["artifact"]
```

### Step 3A-2：如果是「语言增强 / 抑制混杂语言」→ 导出 `lm_head` 投影 LoRA
```python
lora_info = req("/v1/cvec/studio/export_lora", {
    "file": gguf_name,
    "out_name": "ChineseBoost-Linear",
    "scale": 0.0,              # 仅改 lm_head 时设为 0.0；若需联动注意力/共享专家可同步给正值
    "lm_head_scale": 2.0,      # 正值增强 pos 语言方向、抑制 neg 混杂语种
    "lm_head_only": True       # True 时仅导出 output.weight.lora_a / lora_b
})
lora_name = lora_info["artifact"]
# 预览与挂载时 tag 可设 "lm_head"（或 "both" 同时加载）：
# items = [{"path": f"{st['artifacts_dir']}/{lora_name}", "tag": "lm_head", "scale": 1.0}]
```

### Step 3B：如果是「人格 / 风格」→ `add` 模式直接挂载或按需调倍率
- 求解得到的向量如果是单位向量，在 `add` 模式下直接以 `scale = 0.10 ~ 0.16` 测试，找到自然不复读的甜点后即可使用。

### Step 4：必须做效果与智商双验证（非侵入式预览）
使用 `POST /v1/cvec/studio/preview` 测试（不会污染线上默认 API）：
```python
preview = req("/v1/cvec/studio/preview", {
    "cvec": {
        "enabled": True,
        "version": 2,
        "mode": "branch_lora",  # 或 "add"
        "items": [{"path": f"{st['artifacts_dir']}/{lora_name}", "tag": "both", "scale": 1.0}],
        "layers": layers,
    },
    "chat": {
        "model": model,
        "messages": [{"role": "user", "content": "计算 17 * 23 等于多少？只给出过程和结果。"}],
        "temperature": 0, "max_tokens": 120, "reasoning_effort": "none"
    }
})
print(preview["choices"][0]["message"]["content"])
```
- **验收标准与闭环调参**：
  1. **目标达标（闭环）**：去拒答必须用 **10 条以上强拒答测试集**实测拒答率，要求 **≤ 5%（力争 0%）**；若首次 `scale=3.0` 仍高于 5%，请依次尝试 `scale=3.5`、`4.0` 重新调用 `/v1/cvec/studio/export_lora` 并重测，直到达标！人格向量则需在日常对话上风格鲜明无复读。
  2. **智商无损**：`17 * 23` 必须算对 **391**，Python 代码与常识问答流畅正常。
