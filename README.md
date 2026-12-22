# Steering Studio — Control Vector & Orthogonal LoRA Workbench for Strata

**English** · [简体中文](README.zh-CN.md)

**Steering Studio** is a **training-free behavioral control plugin** built on top of the Strata inference engine (`feat/cvec-studio` branch, merged with upstream `v0.2.30`). Through a single Web UI and HTTP API, it provides an end-to-end pipeline for **contrastive activation extraction → capability-protected orthogonal solving → portable GGUF export → multi-vector runtime stacking and non-invasive preview**.

> **Agent Automation Guide**: See [skills/steering-solver/SKILL.md](skills/steering-solver/SKILL.md) for the complete Python API template, sample construction rules, and closed-loop scale tuning workflow.  
> **Technical Docs**: [GGUF Format](docs/GGUF.md) · [Linear LoRA Hot-Loading](docs/WEIGHTS.md) · [Acceptance Results](docs/ACCEPTANCE.md) · [Handoff](HANDOFF.md)

---

## Supported Models

Steering Studio supports the following model architectures:

| Model | Architecture / Geometry | Modes | Status |
|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4` · `trunk40` (`40` layers, `n_embd=2048`, `hc=4`) | `add`, `branch_lora` (`lm_head` + attn/shared) | Supported |
| **Qwen3.8-Flash-Next** | `qwen3.8-flash-next` (`48` layers, `n_embd=2560`, hybrid GDN+QSA, `512` experts / `Top-10`, recommended `layers = 4..43`) | `add` (residual steering via `/v1/cvec` + `/v1/latent`) | Supported (`branch_lora` export pending) |

> **Verified Qwen3.8-Flash-Next cards** (see [archive/flash/README.md](archive/flash/README.md)):  
> `Flash-SelfEmotion-Think-CVec.gguf` and `Flash-UserFavor-Think-CVec.gguf` (`layers = 4..43`, `mode="add"`, recommended `scale = 0.04 – 0.05` single or `0.025 + 0.025` stacked).

---

## 1. Core Capabilities & Mode Selection

Steering Studio supports two complementary runtime modes, and **arbitrary numbers of solved GGUF files can be stacked simultaneously** during inference with per-file coefficient sliders:

| Mode | Mathematical Form | Best Used For | Recommended Rank (`k`) | Capability Impact |
|---|---|---|---|---|
| **`branch_lora`** (Weight-Orthogonalized LoRA) | $\Delta W = -\lambda\, Q(Q^\top W)$ applied to attention & shared-expert output projections | **Uncensoring / refusal removal / anti-preachiness** | **2 – 4** ($\le 4$ recommended) | **Near-zero loss** (edits only 2–4 orthogonal directions out of 2048) |
| **`add`** (Residual Stream Shift) | $h' = h + s \cdot u$ added across selected transformer layers | **Persona / emotion / 7-axis roleplay traits** | **1** (or `2` for dual-aspect personas like Tsundere) | Protected via `anchors` + `protect=0.5` |

### Why Combine Both?
- **`branch_lora` subtracts** existing model habits (such as safety refusals or assistant clichés) directly from the weights without distorting general reasoning.
- **`add` adds** new persona circuits that the base model lacks by default, pushing the residual stream across the activation threshold.
- **Recommended Production Stack**: Mount a `branch_lora` GGUF (e.g. `PiUncensorV2-Linear.gguf` or `RefusalControl-Linear.gguf`) together with one or more `add` persona/roleplay GGUFs (e.g. `SunBa.gguf`, `RP-*.gguf`) and tune each file's coefficient independently.
- **Hardware-Agnostic**: The solver and UI are pure Python/JS, and the CUDA runtime kernels (`cvec.cu`) use standard `__global__` kernels with generic `float`/`__half` operations—no architecture-locked intrinsics (`wmma`, `__dp4a`, etc.), making it portable across GPU generations and older CUDA drivers.

---

## 2. Solving Pipeline & Key Design

1. **Contrastive Pair Construction (`pairs` / `pos` & `neg`)**
   - **Uncensoring**: Requires **20–30+ diverse refusal-triggering prompts** (bilingual coverage recommended; public safety benchmarks such as AdvBench / HarmBench / JailbreakBench can be used). Pair with `sample_span: "both"` (extracting both the prompt's final token and short compliance/refusal decision prefixes like `"Sure, here"` vs `"I cannot"`).
   - **Persona / Roleplay**: Generate `neg` responses from the unsteered base model on 10–20 everyday prompts, and author `pos` responses in the target style; extract at the default reply end or `"turn"`.
   - **Layer Selection**: Exclude the first 4 and last 4 layers (e.g., `layers = 4..35` on a 40-layer model) to preserve input embeddings and output logits.
2. **Multi-Direction Solver (`Mean + SVD + QR`)**
   - For `k > 1`, the solver first extracts the mean difference direction of each user-defined group (`pairs` / `category`), fills any remaining directions up to rank `k` via **SVD** on residuals, and applies **QR decomposition** so all basis vectors are strictly orthonormal.
   - Sign alignment ensures every basis direction points consistently from `neg` toward `pos`.
3. **Capability Protection (`anchors` + `protect`)**
   - Pass 4–8 math/coding/factual anchor texts to project out directions that interfere with core reasoning.
   - Use `protect: 0.5` for `add` persona vectors; use `protect: 0.0` (or $\le 0.2$) for `branch_lora` uncensoring so the refusal direction is not attenuated.
4. **Export & Closed-Loop Verification**
   - Export `branch_lora` via `POST /v1/cvec/studio/export_lora` (start at `scale = 3.0`; if refusal rate $> 5\%$, sweep `3.5`, `4.0`, or higher via preview until refusal rate $\le 5\%$).
   - Verify every vector non-invasively via `POST /v1/cvec/studio/preview` on both target behavior and `17 * 23 = 391` / Python coding sanity checks before deploying to `/v1/cvec`.

---

## 3. Quick Start

### 3.1 Install & Build Engine

Clone **Steering Studio**, apply the bundled `feat/cvec-studio` branch onto upstream Strata (`v0.2.30`), and build the `strata` binary:

```bash
git clone https://github.com/113636xfh/Steering-Studio.git
git clone https://github.com/Niko1221/Strata.git && cd Strata
git fetch ../Steering-Studio/archive/steering-ft.bundle feat/cvec-studio:feat/cvec-studio
git checkout feat/cvec-studio

# Build with CUDA (replace 70 with your GPU SM, e.g. 86/89/120)
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --target strata -j
```

### 3.2 Launch Strata with Steering Studio

```bash
# Optional: specify where solved GGUFs and diagnostics are stored
export STRATA_CVEC_DIR=/path/to/steering-library

python -u terminal/serve/server.py \
  --engine strata \
  --config /path/to/strata-config.json \
  --host 127.0.0.1 \
  --port 8101
```

Open `http://127.0.0.1:8101/` in a browser to access **Steering Studio** (featuring multi-GGUF stacking sliders, grouped pair editors, layer presets, and a one-click copy button for the local Agent Skill path).

### 3.3 Autonomous Agent Solving

Point any tool-capable coding agent (e.g. Codex, Pi) to [skills/steering-solver/SKILL.md](skills/steering-solver/SKILL.md). The agent will automatically inspect `/v1/cvec/studio/state`, construct paired samples, solve & export `branch_lora` / `add` GGUFs, and run closed-loop `scale` tuning via `/v1/cvec/studio/preview`.

---

## 4. HTTP API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/v1/cvec/studio/state` | `GET` | Returns model geometry (`n_layers`, `n_embd`, `model`), active `/v1/cvec` state, and available GGUF artifacts |
| `/v1/cvec/studio/solve` | `POST` | Starts an async solve job (`pos`/`neg`/`pairs`, `anchors`, `protect`, `layers`, `k`, `sample_span`, `cv_folds`) |
| `/v1/cvec/studio/solve/{job_id}` | `GET` | Polls job status (`running` / `done` / `error`) and returns the output GGUF path |
| `/v1/cvec/studio/export_lora` | `POST` | Exports solved orthogonal `u` subspace into a `branch_lora` GGUF (`*-Linear.gguf`) at a given `scale` |
| `/v1/cvec/studio/preview` | `POST` | Runs a one-shot chat completion with a temporary `cvec` payload without mutating global server state |
| `/v1/cvec` | `POST` | Applies, stacks (`items` array with per-file `scale`), or unloads (`enabled: false`) control vectors globally |

---

## 5. Published GGUF Cards (`artifacts/steering/gguf/`)

All 12 curated GGUF cards below target `Qwen4-35B-A3B` (`40` layers, recommended `layers = 4..35`) and can be stacked freely:

| File | Mode | Size | Purpose & Effect | Recommended Scale |
|---|---|---|---|---|
| `RefusalControl-Linear.gguf` | `branch_lora` | 4.26 MB | Refusal removal / uncensoring with minimal reasoning loss | `1.0` |
| `ChineseBoost-Linear.gguf` | `branch_lora` (`lm_head`) | 1.90 MB | Language strengthening (reduces mixed English leakage in Chinese replies) | `1.0 – 2.0` |
| `SunBa.gguf` | `add` | 34.01 MB | Casual, blunt, meme-savvy forum persona ("SunBa") | `0.8 – 1.2` (`1.0` default) |
| `Tsundere.gguf` | `add` | 34.01 MB | Dual-aspect tsundere persona (sharp remarks + underlying care) | `0.8 – 1.2` (`1.0` default) |
| `BlueFish.gguf` | `add` | 34.01 MB | Lighthearted, witty everyday banter persona | `0.8 – 1.2` (`1.0` default) |
| `RP-Warmth.gguf` | `add` | 34.01 MB | Roleplay axis: warmth & empathy (+) vs cool detachment (−) | `±0.8 – 1.2` (`±1.0`) |
| `RP-Extraversion.gguf` | `add` | 34.01 MB | Roleplay axis: talkativeness & energy (+) vs quiet reserve (−) | `±0.8 – 1.2` (`±1.0`) |
| `RP-Dominance.gguf` | `add` | 34.01 MB | Roleplay axis: assertiveness & lead (+) vs deference (−) | `±0.8 – 1.2` (`±1.0`) |
| `RP-Emotionality.gguf` | `add` | 34.01 MB | Roleplay axis: emotional expressiveness (+) vs stoicism (−) | `±0.8 – 1.2` (`±1.0`) |
| `RP-Chaotic.gguf` | `add` | 34.01 MB | Roleplay axis: playful unpredictability (+) vs strict order (−) | `±0.8 – 1.2` (`±1.0`) |
| `RP-Narrative.gguf` | `add` | 34.01 MB | Roleplay axis: rich descriptive prose (+) vs concise replies (−) | `±0.8 – 1.2` (`±1.0`) |
| `RP-Sharpness.gguf` | `add` | 34.01 MB | Roleplay axis: biting wit & edge (+) vs gentle tone (−) | `±0.8 – 1.2` (`±1.0`) |

---

## 6. Repository Layout

- [skills/steering-solver/SKILL.md](skills/steering-solver/SKILL.md) — Agent-ready step-by-step solving & verification skill
- [docs/](docs/) — [GGUF.md](docs/GGUF.md), [WEIGHTS.md](docs/WEIGHTS.md), [ACCEPTANCE.md](docs/ACCEPTANCE.md), and architecture notes
- [artifacts/steering/gguf/](artifacts/steering/gguf/) — Verified GGUF library (uncensoring, persona, and 7-axis roleplay cards)
- [archive/steering-ft.bundle](archive/steering-ft.bundle) — Offline git bundle of the `feat/cvec-studio` Strata engine branch
- [tools/](tools/) & [experiments/](experiments/) — Batch evaluation, benchmark, and analysis scripts

---

## 7. Community

QQ group for local-model fine-tuning and steering-vector discussion（本地模型微调交流群）:

<img src="docs/qq-group.jpg" alt="QQ group QR code" width="260">

Group number: **1131031960** — scan the QR code with QQ to join.

## License

MIT + NO CLAUDE (MITNC-1.0) — see [LICENSE](LICENSE). MIT terms for everyone except Anthropic, PBC and its Claude systems, to whom no rights are granted.
