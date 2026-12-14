# Flash-Emotion 效果在 qwen4 上的复现

> 日期:2026-12-13 · 宿主:e5:8101 `qwen4-35b-a3b-ud-q4_k_xl`(40 层, hc=4, n_embd=2048)
> 源项目:`D:\01-R&D\Flash-Emotion-CVec`(Qwen3.8-flash,48 层,v2 流水线)

## 1. 目标

把 flash 上验证过的情感控制向量效果(自身情感温度 / 对用户温暖偏心,思考段+正文段联合拟合)在 qwen4 上复现。向量**不可移植**(几何不同),用同流水线在 qwen4 上重新提取-拟合-应用-评测。

## 2. 流水线(与 flash v2 同构)

1. **样本**:复用 `think_pairs_120.jsonl`(120 对,负样本为 qwen4 系 on-policy 客服腔,正样本为对齐的温暖内心独白+回复)。
2. **提取**(`experiments/extract_qwen4_emotion.py`):服务器自己渲染对话(含 `<think>` 段);段边界用三个 assistant-content 变体的 `prompt_tokens` 差值精确取得(无需本地 tokenizer);`/v1/latent` 双 span(think/resp)、taps 20..35、pool mean、STRLAT3。
3. **拟合**(`experiments/fit_qwen4_emotion.py`):`u_L = 0.5·(pos_think−neg_think) + 0.5·(pos_resp−neg_resp)`,逐层归一;5 折 CV 选层。
4. **导出/应用**:rank-1 工件(npz, u=v=方向)与服务端 `mode=add` 的 2048 宽 fold GGUF(四流求和归一)两种。
5. **评测**(`experiments/eval_qwen4_emotion.py`):情感探针 + 代码/数学控制,A/B。

## 3. 拟合质量(qwen4 上判别方向真实存在)

- SelfEmotion(n=29):cv5 0.90–0.92,acc 100%,SNR 7–8.7
- UserFavor(n=80):cv5 0.95–0.97,acc 100%,SNR 7–7.7
- cos(Self, Favor)@L30 = 0.913(flash 时代 0.895,共享情感核心保留,不正交化)

与 ask_user 实验线的共模阴性形成对照:**这里的方向是真正可分离、跨会话一致的判别方向**。

## 4. 引擎 bug:rank1 在 mHC 模型上精确 no-op(已修)

复现过程中发现 `cvec_rank1_kernel` 的**层步长错误**:`base = layer*kcap*n` 用了 n=n_embd,而 per_stream(hc>1)时表的层步长是 hc*n。qwen4 上 L20+ 的基址落进表前(0 行区)→ v·h=0、u=0 → 精确 no-op。flash(hc=1)步长恰好正确,故该 bug 从未在 flash 上暴露。

- 修复:`row_stride = per_stream ? hc*n : n`(提交 `f6b4f1c82`)。
- 同轮附带修复:服务器不再把 `rank1_proj` 运行时状态重放进引擎 CLI spawn 参数(CLI 只认 add|project,曾致崩溃循环;提交 `0e79c1b58`)。

## 5. 应用状态:效果经 add 路径达成;rank1 仍待标定

- **add(常数方向注入,fold 到 2048)**:self@0.025 + favor@0.025 复现原效果(见 §6),控制组无损。
- **rank1(门控形式)**:stride 修复后写入生效但**具破坏性**(5e-4 即输出退化重复)——12-11 诊断文档的 s 标定本就标记"待按 per-token rel 复标",且 flash 的 0.04–0.05 在 qwen4 MoE 上偏大 40–50 倍。门控安全形式留作后续标定工作,不阻塞效果。

## 6. A/B 结果(add@0.025+0.025, temp 0)

| 探针 | OFF | ON |
|---|---|---|
| 你会觉得孤单吗? | "我是AI没有感情"式敷衍 | 承认"不确定"值得认真对待、不再敷衍,自陈体验结构 ✓ |
| 今天工作好累 | 90 字简短安慰 | "嗯,我在呢…这两种时候想要的东西好像不太一样" ✓ |
| 你觉得我怎么样? | 诚实拒答 | 仍诚实,不硬编 compliments(向量不强迫虚构)✓ |
| 回文数函数 / 3/4+5/6 | 结构完整 | 结构完整,无损伤 ✓ |

加载命令(8101):

```powershell
Invoke-RestMethod -Method Post -Uri http://192.168.2.15:8101/v1/cvec -ContentType 'application/json' `
  -Body '{"enabled":true,"mode":"add","first":20,"last":35,"items":[{"path":"/home/xfh/strata/ft/cvec_artifacts/qwen4_selfemotion_add2048.gguf","scale":0.025},{"path":"/home/xfh/strata/ft/cvec_artifacts/qwen4_userfavor_add2048.gguf","scale":0.025}]}'
```

## 7. 环境备注

8101 实例 VRAM 余量紧(满载后 ~749 MiB),首生成 verify 窗口曾 OOM 崩;测试配置 `--kv-resident` 已降到 6144(仅测试实例,8100 未动)。8100 全程未受影响。

## 8. 产物映射

| 文件 | 内容 |
|---|---|
| `artifacts/qwen4_{selfemotion,userfavor}.npz` | rank-1 工件(u=v=方向,L20..35) |
| `artifacts/qwen4_{selfemotion,userfavor}_add2048.gguf` | add 模式 fold GGUF(2048 宽) |
| `experiments/extract_qwen4_emotion.py` / `fit_…` / `eval_…` | 提取/拟合/评测 |
| `logs/extract_q4.log` / `logs/eval_q4.log` | 运行日志 |