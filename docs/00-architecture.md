# CVec Studio 总体设计

> 日期:2026-12-11 → 12-12 · 分支 `feat/cvec-studio`(e5 worktree `/home/xfh/strata/ft`)
> 面向:系统理解。实现细节见各节"实现附录",跨会话 AI 记忆另存。

## 1. 目标层

给 Strata 增加一个"控制向量工作室":**对比式提取**激活控制向量(残差流秩一编辑),在运行时**施加与叠加**,并导出标准 GGUF。要解决的行为问题示例:模型调用 `ask_user` 时漏写 `value` 字段(详见 `02-askuser-experiment.md` 的结论边界)。

## 2. 行为层(用户能看到什么)

- **问题组 UI**:每个问题行带自己的正/负样本、问题文本、"生成负样本"按钮(thinking ON,捕获 reasoning trace 作缓存)。
- **求解**:对每个可操控层求解;layer 0 不可操控(运行时 spec 拒绝);k>1 聚类样本不足时自动回退单对比(k=1 pooled)。
- **自动施加**:求解成功即把向量进栈并施加;栈行累积(autoRows),支持**顺序(条件化)组合**——后提取的向量以前面向量为条件。
- **样本编辑器**:每行"Edit samples…",可手工编辑/文件导入正负对。
- **Solve base 选择器**:选一个已保存向量作基底,新提取以其为条件(基底物化为栈行并施加)。
- **导出**:标准 GGUF v3 容器,`strata.cvec.L{n}.B/.A` 张量 + 元数据(`general.architecture`、`strata.cvec.{version,layers,formula}`),32 字节对齐;读回校验。

## 3. 架构层(模块与数据流)

```
前端 cvec-studio.js/css ── HTTP ─ 服务端 plugin cvec_studio.py ── 写 spec ─ 引擎运行时
   │ 求解请求/应用/导出            │ 提取: /v1/latent (tap/span/pool)        │
   │                              │ 求解: 白化/去冲突/聚类回退                │ /dev/shm/strata-cvec-active-<port>.json
   │                              │ 导出: gguf_write (B·A 精确分解)          │ → cvec.cu 内核 (mode 0/1/2)
```

- **读出**:`/v1/latent` 支持 `latent_taps`(层)、`latent_spans`(位置窗)、`latent_pool`(last/mean)、两阶段字符→token 标定;尊重尾随 assistant 消息(chat 丢弃,latent 不丢——这是 fork 点实验的关键接口差)。
- **求解器**:锚轨迹白化 `keep = λ/(σ+λ)`(一个 `protect` 滑杆覆盖"协方差白化 ↔ 硬投影"两端);多向量 Gram-Schmidt 去冲突;`save_artifact`/`load_artifact_full` 的 npz schema(`__meta__.tags.{tag}.layers` + `{tag}/u|v|s/{L}`)。
- **运行时 spec**(引擎侧解析,`cvec_studio_plugin.cpp`):`{kind:"strata-cvec-runtime", version, mode: project|add|rank1_proj, enabled, first, last, single, layers, decode_only, items[{path,scale,tag,arrays{u,v,s base64}}]}`。

## 4. 机制层(为什么这样设计)

- **末点抽取(thinking ON)**:推理模型的行为在 CoT 内部中介(SAS/COAST/POGP 文献),末点 tap 取决策态。
- **秩一公式**:`Δh_L = s_L · u_L · (v_Lᵀh_L)`。`vᵀh` 是状态依赖门控——**全位置施加时,无关上下文自然不触发**(用户决策:保留 rank-1 自门控作为主线机制;位置门控 `decode_only` 仅作可选实验工具,默认关)。
- **顺序组合优于事后叠加**:后向量以前面向量为条件,避免交叉项打架(GS 去冲突是二道防线)。
- **GGUF 容器选择**:llama.cpp 的逐模块 LoRA 键被**故意不用**——残差流编辑只有与引擎权重矩阵一起分解才成立,而 qwen4exp 图里没有"加性写入堆叠残差"模块,任何挂载都是单侧近似;社区消融 LoRA 接受此近似,我们选择文档化而非近似。标准 GGUF v3 + 文档化张量 schema 是精确的。
- **不做 CAA/纯加性**(用户明确指令:先试尽其他一切,保 rank-1)。

## 5. 决策与边界(用户视角)

| 决策 | 理由 |
|---|---|
| rank-1 + 全位置 + 自门控 | 用户决策;自门控即"自然不扰无关上下文"机制 |
| 顺序组合 | 条件化提取避免交叉冲突 |
| 标准 GGUF 导出 | 精确 B·A 分解,无单侧近似 |
| k 聚类回退单对比 | 避免小样本下 UI 默认 k=3 死路 |
| CAA 暂不做 | 用户指令;若低秩线失败再议 |

**能力边界**:本工具面向"可低秩操控"的行为习惯;对共模主导、高维差异的行为(见 02 文档结论),低秩线性残差编辑不在表达域内——这是机制性结论,不是工程缺陷。

## 6. 实现附录(代码位置)

- 前端:`terminal/serve/web/cvec-studio.js` / `cvec-studio.css`(Swiss International Style,1080px 画布)。
- 服务端:`terminal/serve/plugins/cvec_studio.py`(22 个单测 `terminal/serve/test_cvec_studio.py`)。
- 引擎内核:`engine/src/kernels/cuda/cvec.cu`;spec 解析 `engine/src/plugins/cvec_studio_plugin.{hpp,cpp}`;施加调用点 `engine/src/core/layer.cpp`(`block_layer_post`)。
- 关键提交:`b17840edc`…`72ead15d4`(UI/求解/导出链),`cb95ddb0a`(E2),`a67336619`(E1)。