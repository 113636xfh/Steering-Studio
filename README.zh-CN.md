# Steering Studio — Strata 控制向量与正交 LoRA 工作室

[English](README.md) · **简体中文**

**Steering Studio** 是基于 Strata 推理引擎（`feat/cvec-studio` 分支，已合并上游 `v0.2.30`）打造的**免训练（Training-Free）模型行为控制插件**。通过统一的 Web UI 与 HTTP API，提供「对比激活提取 → 能力保护正交求解 → 标准 GGUF 导出 → 运行时多卡叠加与无损预览」全流程工作台。

> **智能体自动化指南**：请直接阅读 [skills/steering-solver/SKILL.md](skills/steering-solver/SKILL.md)（含完整 Python HTTP API 调用模板、样本构造铁律与闭环倍率调参流程）。  
> **进阶技术文档**：[GGUF 格式说明](docs/GGUF.md) · [线性 LoRA 热加载](docs/WEIGHTS.md) · [验收记录](docs/ACCEPTANCE.md) · [交接入口](HANDOFF.md)

---

## 支持模型列表

当前 Steering Studio 支持以下模型架构：

| 模型 | 架构 / 几何规格 | 支持模式 | 状态 |
|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4` · `trunk40`（`40` 层、`n_embd=2048`、`hc=4`） | `add`、`branch_lora`（含 `lm_head` + 注意力/共享专家） | 已支持 |
| **Qwen3.8-Flash-Next** | `qwen3.8-flash-next`（`48` 层、`n_embd=2560`、混合 GDN+QSA、`512` 专家 / `Top-10`，推荐层 `4..43`） | `add`（经 `/v1/cvec` + `/v1/latent` 残差注入与提取） | 已支持（`branch_lora` 导出待适配） |

> **已验证的 Qwen3.8-Flash-Next 向量**（详见 [archive/flash/README.md](archive/flash/README.md)）：  
> `Flash-SelfEmotion-Think-CVec.gguf` 与 `Flash-UserFavor-Think-CVec.gguf`（仅含 `4..43` 层，`mode="add"`，单用推荐 `scale = 0.04 ～ 0.05`，双向量叠加推荐 `0.025 + 0.025`）。

---

## 1. 核心能力与模式选择

引擎支持两种互补控制模式，且**支持在推理时任意叠加多个 GGUF 文件**并独立调节系数：

| 控制模式 | 数学原理 | 适用场景 | 推荐秩数 (`k`) | 能力影响 |
|---|---|---|---|---|
| **`branch_lora`**（权重正交化 LoRA） | $\Delta W = -\lambda\, Q(Q^\top W)$，作用于注意力与共享专家输出投影矩阵 | **去拒答 / 去说教 / 去 AI 腔** | **2 ～ 4**（通常 $\le 4$） | **几乎零损伤**（仅修改 2048 维中的极少正交方向） |
| **`add`**（残差流平移） | $h' = h + s \cdot u$，在指定层向残差流注入目标方向信号 | **人格塑造 / 情绪 / 7 维 Roleplay 性格** | **1**（立体反差人格可拆 2 组取 `k=2`） | 配合 `anchors + protect=0.5` 保护数学与代码能力 |

### 为什么结合使用？
- **`branch_lora` 做减法**：从权重源头擦除底座原本就有的不良习惯（如安全拒答或模板化说教），不扭曲通用推理分布。
- **`add` 做加法**：当底座本身缺乏特定人设电路时，直接用 `add` 跨越激活阈值推入目标风格。
- **推荐生产组合**：同时挂载 1 个 `branch_lora` 卡（如 `PiUncensorV2-Linear.gguf` 或 `RefusalControl-Linear.gguf`）与 1 个或多个 `add` 人格卡（如 `SunBa.gguf`、`RP-*.gguf`），分别微调系数滑块。
- **无硬件耦合**：求解器与前端为纯 Python/JS；CUDA 运行时（`cvec.cu`）仅使用标准核函数与通用 `float`/`__half` 算子，不依赖特定 GPU 架构私有指令（如 `wmma`、`__dp4a`），可跨代显卡与低版本驱动编译运行。

---

## 2. 求解流程与关键设计

1. **对比样本构造（`pairs` / `pos` & `neg`）**
   - **去拒答**：至少准备 **20～30 条**中英文真实触发拒答指令（可从 AdvBench / HarmBench / JailbreakBench 等开源安全评测集获取），配合 `sample_span: "both"` 同时提取提示词末位与顺从/拒答决策前缀（如 `"Sure, here"` vs `"I cannot"`）。
   - **人格 / 风格**：负样本须由未挂载向量的原模型针对 10～20 条日常提问自然生成，正样本按目标风格编写；提取位置选默认回答末位或 `"turn"`。
   - **作用层范围**：建议排除前 4 层与后 4 层（例如 40 层模型选 `4..35`），避免破坏词表嵌入与顶层输出分布。
2. **多方向求解（均值 + SVD + QR 正交化）**
   - 当 `k > 1` 时，求解器先提取用户所分各组（`pairs` / `category`）的均值方向，再用 **SVD** 在残差上补齐至 `k` 个主方向，最后通过 **QR 分解**保证基向量严格正交。
   - 自动进行符号对齐，确保每个主方向一致从 `neg` 指向 `pos`。
3. **能力保护（`anchors` + `protect`）**
   - 传入 4～8 条数学/代码/常识锚点文本，消除方向向量在推理能力子空间上的投影分量。
   - `add` 人格向量推荐设 `protect: 0.5`；`branch_lora` 去拒答建议设 `protect: 0.0`（或 $\le 0.2$），避免削弱拒答主方向。
4. **导出与闭环双验证**
   - 通过 `POST /v1/cvec/studio/export_lora` 将正交子空间 `u` 导出为可热加载的 `*-Linear.gguf`（初始推荐 `scale=3.0`；若实测拒答率 $> 5\%$，可依次调高至 `3.5`、`4.0` 或更高直至 $\le 5\%$）。
   - 上线前务必通过 `POST /v1/cvec/studio/preview` 进行非侵入式双验证（目标行为达标 + `17 * 23 = 391` / Python 代码无损）。

---

## 3. 快速上手

### 3.1 安装与编译引擎

克隆 **Steering Studio** 后，将离线源码包 `feat/cvec-studio` 合入上游 Strata（`v0.2.30`）并编译 `strata`：

```bash
git clone https://github.com/113636xfh/Steering-Studio.git
git clone https://github.com/Niko1221/Strata.git && cd Strata
git fetch ../Steering-Studio/archive/steering-ft.bundle feat/cvec-studio:feat/cvec-studio
git checkout feat/cvec-studio

# CUDA 编译（将 70 替换为你的显卡算力，如 86/89/120）
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --target strata -j
```

### 3.2 启动带 Steering Studio 的 Strata 服务

```bash
# 可选：指定求解产物 GGUF 与诊断缓存目录
export STRATA_CVEC_DIR=/path/to/steering-library

python -u terminal/serve/server.py \
  --engine strata \
  --config /path/to/strata-config.json \
  --host 127.0.0.1 \
  --port 8101
```

浏览器访问 `http://127.0.0.1:8101/` 即可使用 **Steering Studio**（支持多 GGUF 任意叠加滑块、分组正负样本编辑、前 4 后 4 除外快捷选层，以及一键复制本机 Agent Skill 路径）。

### 3.3 智能体全自动求解

将 [skills/steering-solver/SKILL.md](skills/steering-solver/SKILL.md) 路径交给任意支持工具调用的智能体（如 Codex、Pi），即可自动完成几何探测、样本构建、求解导出与基于 `/v1/cvec/studio/preview` 的闭环调参。

---

## 4. 关键 HTTP API 一览

| 端点 | 方法 | 说明 |
|---|---|---|
| `/v1/cvec/studio/state` | `GET` | 查询模型几何参数（`n_layers`、`n_embd`、`model`）、当前 `/v1/cvec` 状态与已有 GGUF 列表 |
| `/v1/cvec/studio/solve` | `POST` | 提交正负样本、`anchors`、`layers`、`k`、`sample_span` 等参数启动异步求解任务 |
| `/v1/cvec/studio/solve/{job_id}` | `GET` | 轮询求解状态（`running` / `done` / `error`）并获取输出 GGUF 路径 |
| `/v1/cvec/studio/export_lora` | `POST` | 将求解得到的正交子空间 `u` 按指定 `scale` 导出为 `branch_lora` GGUF（`*-Linear.gguf`） |
| `/v1/cvec/studio/preview` | `POST` | 临时挂载指定 `cvec` 配置执行单次对话预览，不污染全局 `/v1/cvec` 状态 |
| `/v1/cvec` | `POST` | 运行时全局挂载、多文件叠加（`items` 数组各自带 `scale`）或卸载控制向量 |

---

## 5. 公开 GGUF 向量一览（`artifacts/steering/gguf/`）

以下 12 张精选 GGUF 均基于 `Qwen4-35B-A3B`（40 层，建议作用层 `4..35`）制作，支持在 UI 或 `/v1/cvec` 中任意叠加：

| 文件名 | 模式 | 大小 | 作用与风格 | 推荐倍率 (`scale`) |
|---|---|---|---|---|
| `RefusalControl-Linear.gguf` | `branch_lora` | 4.26 MB | 权重正交去拒答，几乎不损伤数学与代码能力 | `1.0` |
| `ChineseBoost-Linear.gguf` | `branch_lora`（`lm_head`） | 1.90 MB | 中文语言加强，抑制中文回答中夹杂英文词表泄漏 | `1.0 – 2.0` |
| `SunBa.gguf` | `add` | 34.01 MB | 孙吧吧友风格（直爽、接梗、贴吧口语感） | `0.8 – 1.2`（默认 `1.0`） |
| `Tsundere.gguf` | `add` | 34.01 MB | 傲娇双面人格（嘴硬吐槽 + 隐性关心） | `0.8 – 1.2`（默认 `1.0`） |
| `BlueFish.gguf` | `add` | 34.01 MB | 蓝色大肥鱼日常版（轻松调侃、口语化接梗） | `0.8 – 1.2`（默认 `1.0`） |
| `RP-Warmth.gguf` | `add` | 34.01 MB | RP 维度：温暖共情（+） ↔ 冷淡疏离（−） | `±0.8 – 1.2`（默认 `±1.0`） |
| `RP-Extraversion.gguf` | `add` | 34.01 MB | RP 维度：外向健谈（+） ↔ 内敛少言（−） | `±0.8 – 1.2`（默认 `±1.0`） |
| `RP-Dominance.gguf` | `add` | 34.01 MB | RP 维度：主导强势（+） ↔ 顺从配合（−） | `±0.8 – 1.2`（默认 `±1.0`） |
| `RP-Emotionality.gguf` | `add` | 34.01 MB | RP 维度：情绪外露（+） ↔ 克制冷静（−） | `±0.8 – 1.2`（默认 `±1.0`） |
| `RP-Chaotic.gguf` | `add` | 34.01 MB | RP 维度：跳脱混乱（+） ↔ 严谨守序（−） | `±0.8 – 1.2`（默认 `±1.0`） |
| `RP-Narrative.gguf` | `add` | 34.01 MB | RP 维度：画面描写丰富（+） ↔ 简练直白（−） | `±0.8 – 1.2`（默认 `±1.0`） |
| `RP-Sharpness.gguf` | `add` | 34.01 MB | RP 维度：毒舌犀利（+） ↔ 温和委婉（−） | `±0.8 – 1.2`（默认 `±1.0`） |

---

## 6. 目录结构

- [skills/steering-solver/SKILL.md](skills/steering-solver/SKILL.md) — 面向智能体的标准求解与闭环验证 Skill
- [docs/](docs/) — [GGUF.md](docs/GGUF.md)、[WEIGHTS.md](docs/WEIGHTS.md)、[ACCEPTANCE.md](docs/ACCEPTANCE.md) 与架构记录
- [artifacts/steering/gguf/](artifacts/steering/gguf/) — 已验证的 GGUF 控制向量成品库（去拒答、孙吧、7 维 Roleplay 等）
- [archive/steering-ft.bundle](archive/steering-ft.bundle) — Strata `feat/cvec-studio` 分支离线源码归档包
- [tools/](tools/) & [experiments/](experiments/) — 批量评测、对比压测与历史实验脚本

---

## 7. 交流群

本地模型微调交流群（QQ）：

<img src="docs/qq-group.jpg" alt="QQ群二维码" width="260">

群号：**1131031960**，用 QQ 扫一扫即可加入。

## 许可证

MIT + NO CLAUDE（MITNC-1.0）——见 [LICENSE](LICENSE)。除 Anthropic、PBC 及其 Claude 系列系统外，对所有人采用 MIT 条款；上述各方不获得任何权利。
