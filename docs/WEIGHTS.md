# Qwen4 权重投影

## 已实测的目标

层号从 0 开始。每项的完整名称为 `blk.{层号}.{名称}.weight`。源模型 qwen4-35b-a3b-trunk40.gguf。每个目标各有一对 .lora_a 和 .lora_b，rank 4，alpha 4。

|层|输入侧 W(I+P)|输出侧 (I+P)W|
|---|---|---|
|25、29、33 线性注意力|attn_qkv、attn_gate|ssm_out|
|31 全注意力|attn_q、attn_k、attn_v|attn_output|
|上述全部四层的 MoE 共享专家|ffn_gate_shexp、ffn_up_shexp|ffn_down_shexp|

共 13 个注意力矩阵、12 个共享专家矩阵。未改共享专家混合系数 ffn_gate_inp_shexp、MoE 路由、独立路由专家、归一化、词表和输出头。旧版 HC 8 个矩阵另存，未叠加。

## 投影含义

前一层的四路 2048 维读写方向复用到本层。对四个方向的外积取平均，P = gain × s × Σ(uᵢvᵢᵀ)/4。输入侧的增量为 WP，输出侧为 PW。仅对选定线性算子等价。跨流混合、归一化、非线性门控和动态限幅都无法靠该静态公式还原。多位置同时施加可能累积。只支持 main 单方向文件，四路合计用满单矩阵 rank 4。

运行目录为 E5 ~/strata/steering-run，需同级 ft 和 .venv，脚本在 experiments/steering。向量源文件归档为 artifacts/steering/BlueFish.npz。新目录不得已存在。下例复现放大量化信号的压力测试，100 不是推荐人格强度。

```sh
OPENBLAS_NUM_THREADS=3 ../.venv/bin/python branch_fold.py /strata/data/qwen4-35b-xl/qwen4-35b-a3b-trunk40.gguf vectors/BlueFish.npz branch-new --layers 25 29 31 33 --groups both --gain 100
```

可单选 attention 或 shared。其他层需有前层向量和匹配的模型目录。现在只生成浮点 adapter.gguf 和 report.json。Q8 文件仅读取，用于推导浮点 A/B。

## 热加载

Steering 打开 Linear LoRA，填写服务器上的 GGUF 路径，选择范围和强度，点 Load LoRA。Disable 卸载。替换会清空上次的默认 API 应用选择。模型可直接向 8101 的 /v1/cvec POST 下列 JSON。

```json
{"version":2,"enabled":true,"mode":"branch_lora","items":[{"path":"/home/xfh/strata/steering-run/branch1/adapter.gguf","scale":1,"tag":"both"}]}
```

tag 可选 attention、shared 或 both。可加顶层 layers 数组筛选。卸载用 `{"version":2,"enabled":false,"mode":"project"}`。基线走 /v1/chat/completions，试验走 /steering/v1/chat/completions。更换时独占控制、清理旧图并刷新缓存标识。当前只接收一份适配器，替换当前向量栈，覆盖整个时间范围。CUDA 构建需启用 STRATA_WITH_LOOP，实测为 40 层 Qwen4 的预填充及 MTP verify 路径。已补入独立单 token 旁路，并通过移除 MTP 后的单 token verify 对照。当前 native pack 仍需 --spec 至少 2，独立绕过 verify 的路径未整模验证。

## 测试结果

在原 Q8 基座计算 y 后以 FP32 累加 scale × alpha/r × B(Ax)。不改基座权重或文件。25 个浮点目标逐项读回通过，最大相对增量误差 3.29e-7。CUDA parity 覆盖十类目标及开关、卸载。hot.log 与 hot_shared.log 记录同进程七次换载，修复预填充行宽后另有 plain-hot.log、plain-shared.log 及 combo.log，21 次默认 API 文本均等于基线，零强度逐字相同，两组卸载均恢复。注意力和联合模式改变开放题文本。共享专家在 1 倍下三题均相同，正负 8 倍均改变两题。不能从这些测试推断风格提升。

历史对照见 branch1.json、original.txt、branch1.txt。直接写回 Q8_0 的增量相对误差中位数 90.82%，已移除该写回路径和派生文件。若未来固化，只用原始 BF16 母版合并后再量化。当前模型目录未提供完整 BF16 母版，未做离线固化。
