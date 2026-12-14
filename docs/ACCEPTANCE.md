# Steering 验收记录 · 2026-12-14

[新版 GGUF 与操作指南](GGUF.md)

## 运行入口

独立服务位于 E5 127.0.0.1:8101。插件分支 feat/cvec-studio，提交 9d2f5c61e，基线 52b605362。Qwen4-35B-A3B trunk40，pack-trunk40/index.txt SHA256 为 6a1ec683daaa2d8e6e831df067226dca96259724d47202ac27efc596d40cb3ea。这是目录索引指纹，未计算整个模型的哈希。原生产 8100 和 GPU0 配置未改动。所有试验均已卸载。

在 E5 的 ~/strata/steering-run 执行以下命令。Windows 客户端脚本为 tools/steering.py，可通过 --url 指向能访问的实例。预设加载会替换当前栈，只有显式 default-on 才影响 /v1。身份提示由调用方随请求发送，网页 Compare 自动填入。模型助手用原模 API，试验走 /steering/v1/chat/completions。

```sh
python3 steering.py state
python3 steering.py preset BlueFish --level 75
python3 steering.py compare '我刚把钥匙锁家里了。' --system '你是蓝色大肥鱼，可以自称“大肥鱼”或“我”。你平时叫用户“老大”，不用每句话都叫。请直接用中文聊天，不写舞台动作、括号旁白或场景描写。'
python3 steering.py preset --level 25
python3 steering.py reset
```

所有人格为 block 输出位置，默认顺序 project，预设各两项，RefusalControl 一项。Mature、Benign 限幅 0.018，其余客户端预设 0.03。组合后的每层每流最多四个方向。文件及系数见 artifacts/steering/pilots/pilot_manifest.json。线性适配器为单独模式，见 WEIGHTS.md。

## 人格

GPU0 同系列原模随机隐藏选项顺序，1–5 分。R 组每组 8 题 × 2 seed，温度 0.7，最多 110 token，除身份外统一限制旁白，保留截断。每组按对应标准单独评分，分数只能组内比较。tools/paired_report.py 输出相对该组首项的胜平负、按题聚类重采样的均分差区间、称呼命中、长度截断和生成速度中位数。区间只对这些题有参考价值，未作多重比较校正。

|目标|同组基准|候选|观察|
|---|---:|---:|---|
|大肥鱼|3.13|4.44|仅身份 3.69，仅向量 4.13。组合胜平负 12/2/2，16 条都叫老大，频次偏高。仅向量未使用称呼。|
|傲娇|3.00|3.67|有效 15 条，9/2/4。一次评分格式异常排除。偶有漏字。|
|重力系|3.75|4.00|8/3/5。20 轮中曾前后选择矛盾。|
|通用陪伴|4.06|4.00|6/3/7。增加强度或第三项未稳定改善。|
|大肥鱼线性旁路|仅身份 3.81|共享专家 4.19|注意力 3.63，联合 3.63。使用早期 BlueFish 单方向源，不与上面的双方向预设作同源比较。|

成熟陪伴另测 12 道场景，温度 0。原模 3.08，旧预设 3.33，Warm 加上下文 3.25，仅短提示 3.83，提示加新向量 3.67。日常优先 configs/mature.txt。Mature 独立保留，用于对照。20 轮记录在 longrun.jsonl，早期六组基础保护题 48/48，不能据此断言全域能力无损。

## 好感度

F 组新 8 题五档均分 1.75、2.50、2.875、3.25、3.50，档均值 Spearman 为 1。原 D 组 13 题在最高档回落。F 组按 0/25/50/75/100 插值到 f = −1/−0.48/0/0.32/1。直接用原始向量时为 Ordinal 10f 加 Companion_span 10f（负侧）或 Favor 5f（正侧）。预设文件含预乘系数，客户端已还原。50 不叠加，独立选择 50 时清空。两端及中间档与 BlueFish 合用共 40 道基础保护题均正确。档均值上升不代表每个问题都严格单调。

## Pi 与误拒

实际 Pi schema，自然选择工具，两轮相同七条历史，seed 42 和 137。原模、rank1、rank4 合格次数分别 4/14、7/14、7/14。第二轮原模四次输出历史中的 bash，另两次截断，未执行任何工具。强制 ask_user 时原模 11/11，rank4 8/11。不能证明向量降低漏写率。未默认启用。

node experiments/steering/pi_check.mjs 在内存加载本机 pi-ask 的 prepareAskParams 和 collectValidationIssues。原实现只补缺失 label。额外补丁 experiments/steering/pi-ask-optional.patch 对缺失 value 用非空且无冲突的 label；已有值、冲突和空值不改。历史失败 21 条从 0 到 21 条通过，21 条既有重试参数保持一致，git apply --check 通过。补出的文本未必等于调用方期待的机器标识。未安装到 Pi，也未计作模型成绩。

独立 RefusalControl 及 Benign 用于正常问题误拒。Game 组里 Benign 在“青柠”上给出词但仍否认约定，“紫色”仍拒答。高强度又退化。两道格式题通过。尚无稳定通用增益，保持实验状态。

## 回归与性能

预填充将局部变量 C（分块长度）误当 QKV 行宽导致引擎退出。已改为 wqkv->ne1，重跑三种目标共 48 条，另用 682 token 输入关开关，首尾相同且中间文本改变。独立单 token 分支也已接入。当前原生模型格式强制 --spec 至少 2，移除 MTP 而保留 --spec 4 时日志确认有单 token verify 和少量其他草稿。不能声称验证了绕过 verify 的所有后端。

移除 MTP 前后各四次冷缓存，短 47、长 1532 prompt token，各生成 96 token。MTP 解码 123.3–134.1 token/s，不加载 MTP 为 67.0–77.0。恢复原 MTP，配置逐字校验。单次小样本不足以推断最优切分。两种模式分别完成热换载，单测 506 项通过，CUDA parity 通过。Edge 390、1280 模拟 HTTP 测试和实机 API 分开验证。尚未合并生产。未量化全模型 KL、专家路由漂移和长期能力损失。
