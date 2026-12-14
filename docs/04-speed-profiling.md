# 04 · 速度剖析与优化(2026-12-13,8101 / qwen4-35B-A3B,Q4_K_XL,GPU1+2 PP2,MTP spec4)

## 1. 工具

`experiments/stage_profile.py`:每工作负载记录客户端总时、引擎日志阶段行(prompt 读 ms/tok/s、生成 ms/tok/s)、MTP 草稿接受率、nvidia-smi 利用率/显存采样;统一预热协议(先用无关对预热,消除冷引擎适应态混杂)。变体配置 `/tmp/ft-gpu12-8101-<v>.json` + `/tmp/restart8101v.sh <cfg>` 逐配置重启实测。

## 2. 基线阶段耗时(同协议)

| 阶段 | 2.8k 提示 | 6.1k 提示 | GPU util(均值) | 备注 |
|---|---|---|---|---|
| prefill(冷 KV) | 2541 ms = 1086 tok/s | 4190 ms = 1450 tok/s | 33–55% | 随 token 线性 ⇒ 每 token 核成本主导 |
| prefill(暖适应态长运行实例) | ~1400 ms = 1965 tok/s | ~2633 ms = 2307 tok/s | — | 专家缓存/适应态本身值 ~2× |
| decode 128 tok | 615 ms = 208 tok/s | 742 ms = 172 tok/s | 26–50% | MTP 接受 73–88% |
| 每 verify 步 | ~17 ms | — | — | 其中 4-token 计算仅 ~3 ms ⇒ 开销主导 |

负载下采样:时钟 1185–1530 MHz(名义 1530)、功耗贴 150W 上限(卡规格 250/300W)⇒ **持续降频 ~15–22%**。

## 3. 理论上限 vs 实测

几何:40 层,hidden 2048,16Q/2KV,256 专家 top-8,专家 FFN 512,主干 24.1 GB。活动参数 ≈3B ⇒ Q4_K 活动字节 ≈1.8 GB/token。

- **decode 带宽下限**:1.8 GB / 900 GB/s ≈ 2.0 ms/token ≈ **500 tok/s**(单流)。实测 172–250 ⇒ 理论余量 2–2.9×,但实测瓶颈是**开销**(每步 17 ms 中计算仅 3 ms:PP 两阶段串行 + 草稿循环同步 + 采样),不是带宽。
- **prefill 计算下限**:6 GFLOP/token;V100 fp16 张量 125 TFLOPS(150W 降频后 ~0.8×)⇒ 现实 5k–10k tok/s。实测冷 1.1–1.5k(≈9–14 TFLOPS,12% 利用率)⇒ 余量 3–7×,瓶颈是 **Volta 上 Q4_K 反量化/专家 gather 的核效率 + PP 串行 + 冷专家 PCIe 流送**。

## 4. 旋钮扫(全部同协议,8101 逐配置重启)

| 变体 | prefill 2.8k/6.1k | decode 2.8k/6.1k | 结论 |
|---|---|---|---|
| base | 1086/1450 | 208/172 | — |
| spec6 | 1084/1469 | 223/172 | 平 |
| spec8 | 1051/1455 | 250/154 | 平/噪声 |
| pre8k | 1053/1069 | 232/182 | 6.1k 更差 |
| split20 | —/1388 | —/114 | 更差 |
| pre1k | 595/595 | 85/53 | 崩(开销主导) |
| **pre2k** | **1234/1553** | 242/176 | **+7–13%,唯一正收益** |
| minp2 | 1080/1438 | 222/165 | 平 |
| combo | 962/1439 | 199/153 | 平 |

**结论:配置层最高 ~1.15×,2× 不可达。** 已把 `--prefill 2048` 设为 8101 推荐值(基配置备份 `.bak-prefill`)。

## 5. 2× 的现实路径(成本标注)

1. **解功耗墙**(需 sudo,用户操作):`sudo nvidia-smi -pl 250` ⇒ 预期 +15–20%(两阶段都吃降频)。
2. **核工程**(周级):Volta 张量核 Q4_K 反量化路径、专家 gather 融合、草稿+验证融合去同步 ⇒ 理论 2–4×,是唯一能到 2× 的方向。
3. **批处理**(并行流 ≥2):权重读摊薄,聚合吞吐 ~2×+,单流 ~1.0–1.3×;若指标是吞吐即达标。
4. 拓扑无解:无 NVLink、x8 链路、GPU3 为 gen2 x4 慢槽、GPU0 被 8100 占满。

KV 按指示保持 int8 不动。
## 6. 批处理路径实测(parallel,补充)

`experiments/conc_probe.py`(N 并发流,逐流+聚合 tok/s):

| 配置 | n=1 | n=2 | n=4 |
|---|---|---|---|
| parallel=1 | 208(单流基线) | 聚合 34(45.8+17.2,互踩) | — |
| parallel=2 | 158 | 聚合 32(16.2/16.1,更差) | 聚合 155(75/69/39/39) |

两路不同会话并发时对话缓存 park/restore 互踩,parallel=2 不产生干净聚合翻倍;已回退 parallel=1(备份 `.bak-parallel`),保留 prefill=2048。**批处理亦非 2× 路径。**

## 7. 头脑风暴 + 网上调研 + 第二轮执行(2026-12-13 晚)

### 7.1 头脑风暴(候选杠杆)
CUDA graphs / 专家缓存驻留 / PCIe 专家流送 / PP 串行 / MTP 草稿同步 / CPU-share / 路由上 GPU / max-context 换显存 / 批处理 / 功耗墙 / 核工程。

### 7.2 网上调研要点(V100/MoE/投机解码)
- **CUDA graphs**:decode 固定形状,图化去发射税;SGLang/vLLM 数据 4.8×(launch-heavy 27B 混合架构)。**本引擎已默认开 graphs**("zero-doorbell graph"),非增量。
- **decode 是带宽+发射限制**:V100 脊点 139 FLOP/byte;Q4 权重 M=1 时 AI≈4 ⇒ 时间≈字节/带宽。实测最佳 GEMV 718 GB/s(80% 名义)。
- **投机解码是 V100 最大单杠杆**(MTP 2.4×);草稿窗口按上下文调(短 16/长 3)。
- **无 NVLink 时**:host 内存 3.5–4.9 GB/s ⇒ "一轮需要的任何东西都不在 PCIe 对侧";专家缓存 + 预取(MoE-Infinity/SMoE)2–3×;非对称 TP +18% decode(2×V100)。
- **Volta 核工程**(ninfer-volta 实证):单图 DFlash2+verify 104.8 tok/s 单流@V100-PCIe-32G;融合 RMSNorm/HC 到 GEMV 前置;128 行/CTA prefill;split-KV。
- **prefill 核**:tensor-core 反量化到 FP16 跑 mma.m8n8k4(Strata 上游 PR #540/#600,本树已含)。

### 7.3 引擎内置阶段 profiler(本轮新发现)
`STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1`(serve 路径,逐请求打印):

| 阶段/窗口(ms) | stage0 | stage1 |
|---|---|---|
| GDN 核(q8+gemv/rec/out-proj/quant) | ~2.2 | ~2.1 |
| **VRAM hits(专家缓存命中计算)** | **1.16** | **1.07** |
| **超连接混合(hc0/hc1 norm+down+up)** | **~3.0(含 norm 1.78)** | ~1.4 |
| QSA 注意力全族 | ~1.5 | ~1.4 |
| head | — | 0.73 |
| 合计 | 8.75 | 7.09 |

15.8 ms/窗口 × 38 窗口 ≈ 600 ms,与 96 tok@143 tok/s 吻合。decode 不是带宽也不是发射税:**每窗口固定开销(HC 混合、专家命中计算、注意力小核)主导**,每窗口只摊销 ~2.2 个 token。

### 7.4 第二轮旋钮扫(warm 协议)
| 变体 | prefill 2.8k | decode | 结论 |
|---|---|---|---|
| base | 1086 | 208 | — |
| **CPU_SHARE=0** | **1226(+13%)** | 204 | **采纳** |
| pre3k | 1067 | 182 | 差 |
| native-router | 引擎崩 | — | 实验标志,弃 |
| spec6+minp3 | 1219 | 205 | 与 cpu0 同幅,归因方差 |

### 7.5 结论
配置层累计 +13%(prefill,cpu0);**2× 仍需核工程**,阶段表给出靶点:HC 混合融合(~3–4 ms/窗口)、VRAM-hit 专家计算路径(2.2 ms)、窄 GEMV 带宽利用、每窗口摊销 token 数(草稿质量)。硬件侧:150W 功耗墙(用户 sudo)另值 +15–20%。

## 8. 8100 配置核查与移植实验(2026-12-13 晚)

8100(单卡 GPU0,专家 host-RAM + 缓存,parallel=2)带 8101 没有的优化套件:env 36 项(`HC_Q8`/`HC_UPMIX`/`QFUSE`/`GU_SWIGLU`/`GR_V70`/`GDN_REC_WARP`/`Q8_V70`/`FUSE_DECODE`/`PA_V70_FAST`/`PF_*` 预填充融合/`EXP_MODE`/`COALESCE_PREFILL`/`SLOT_COPY_*`/`CKPT_POOL*` 等)+ `--suffix-draft 8 --lookup-chain 2 --adapt-async 1`。

**移植到 8101(PP2 + 专家 100% 驻留)实测不增益**:p1 prefill 1169 vs 基线 1226、p8 decode 153 vs 172,略差。这些标志为单卡流送拓扑调优,在 PP2 驻留拓扑下中性或有害(尤其 PF_*/COALESCE 批处理类)。**不采纳**,8101 已回退基配置。

教训:8100 与 8101 是两种拓扑,优化套件不可跨拓扑照搬;阶段表(§7.3)仍是 8101 的正确靶点地图。

## 9. 8100 长 prefill 振荡诊断与预取机制(2026-12-13 深夜)

用户观测:长 prefill 时 GPU 利用率 100%↔0% 振荡。机制 = **专家取数与计算不重叠**(算一窗口→停等 PCIe 流送→再算)。

- 8100 实测:干净态 6.1k prefill 1245 tok/s(与 8101 同量级,基线不慢);与 267k 长会话并发时 649 tok/s(专家缓存 33.4% 覆盖,长会话碰全专家→流送绑定)。
- 启动布局:PCIe 12 GB/s;专家缓存 3417/10240 槽(6.64 GiB),被 batch-2(2.06 GiB)+kv-resident(~0.9 GiB)+draft head 挤压;自适应层反应式(每 2 窗口 192 次异步换入)。
- **引擎现成开关 `STRATA_L3_PF=1`(默认关)**:router lookahead——GPU 算第 N 层注意力期间,worker 按 N+1 层路由预测预取非驻留专家(top-4,`STRATA_L3_PF_TOP`)。即 MoE-Infinity 式稀疏感知预取的引擎内等价物;另有 `STRATA_IO_PREFETCH`/`STRATA_COLD_OVERLAP`(默认开)做层内 I/O 重叠。
- 配置层(腾 VRAM 给缓存 33%→~46%)预期长会话 +20–30%;**2× 需 L3_PF 预取**。
- 测试床尝试:GPU3 8103 实例被用户叫停(用户正用 GPU3 做别的任务),进程已清、无残留;**A/B 数据作废**(首轮误打 8101,次轮被中断)。L3_PF 验证暂无可用测试床:GPU3 禁用、8101 专家全驻留(预取无意义)、8100 为日常驱动。

## 10. 8100 安全网与 L3_PF 实测/回滚(2026-12-13 凌晨)

**安全网(用户要求,先建后测)**:systemd user unit `strata-qwen4-8100.service`(Restart=always, RestartSec=3, linger=yes)接管 8100;崩溃自动拉起已实证生效。今后重启 8100 用 `systemctl --user restart strata-qwen4-8100`,配置 `~/.local/state/strata-e5-2gpu/profile-gpu0.json`(备份 `.bak-l3pf-*`)。

**L3_PF A/B(8100,6.1k prefill,利用率采样)**:
| 配置 | prefill | 低占用采样 |
|---|---|---|
| 基线 | 896 tok/s | 19/32 |
| L3_PF=1 | 1080(+20%) | 13/24 |
| +L3_PF_TOP=8 | 1121(+25%) | 13/23 |

振荡减轻但**开头 ~2.6s 零占用 stalls 仍在**(首窗口反应式取数 + PLE 冷行),这是到 2× 的主缺口。用户 300k 长会话期间引擎曾退出一次(无明确 crash 行,server 自动重启)——**实验标志在驱动上不赌,L3_PF 已回滚**。

**结论**:8100 prefill 的 2× 需要引擎级(首窗口预取/持久驻留/PLE 行预取),配置层 +25% 封顶;L3_PF 留作未来在可牺牲实例上复验的候选。

## 11. 引擎重复崩溃根因:host OOM(2026-12-13 凌晨结案)

内核日志实证(14:51,早于 L3_PF):`oom-kill ... Killed process (strata-host) anon-rss 30.6GB + shmem 18.3GB`——**全局 OOM 杀的是 8100 的 host 进程**,非引擎代码 bug、非 L3_PF。

内存账(94GB 主机):8100 strata-host ≈ 42–49GB(专家 arena 19.9GB pinned + 300k 会话 KV pinned ~13GB + 快照缓存 ≤9GB)+ 8101 strata-host 24.9GB(arena 19.9GB 常驻)⇒ 长会话一涨即撞顶。

**处置**:停 8101(实验线已关,可一条命令重启)释放 25GB(available 22→47);8100 保留 systemd 自动重启兜底;conversation-cache-mib 9216 不动(长会话快照需要)。

**残余风险**:若他者再占 >40GB 仍可 OOM;无 sudo 不能给 strata-host 设 oom_score_adj。再发时先 `journalctl -k | grep oom`。

## 12. 重试代理 + 8100 优化配置定稿(2026-12-13 深夜)

**重试代理(用户要求手搓)**:`/home/xfh/strata/failover_proxy.py`,systemd user unit `strata-failover-proxy`(8104 → 8100,Restart=always)。任何失败(连接拒绝/重置、HTTP≥500、draining)按 5s 定时整体重试直到后端恢复;首字节前重试,流式干净。实测:8100 重启期间经 8104 的请求 32s 后 200。客户端改指 8104 即对重启免疫。

**OOM 根因结案后复应用的 8100 配置**(GPU1/2/3 归用户纯显存实验,不碰):
| 项 | 值 | 实测 prefill |
|---|---|---|
| 基线 | — | 896 tok/s |
| +L3_PF=1+TOP=8 | 复应用 | 1042–1121 |
| +ADAPT_FETCH=2 | 单卡专用档 | ~1100 |
| prefill 4096 | 拒绝 | 907 |

定稿:prefill 8192 + L3_PF + TOP8 + ADAPT_FETCH=2,**+23%**。截图证据(爆发 ≤60% 非满载 + 开头零占用)仍指出引擎级缺口(首窗口反应式取数、PLE 冷行),配置层到此为止。
