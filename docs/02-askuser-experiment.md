# ask_user 缺 value 习惯:控制向量实验线全记录与结论

> 日期:2026-12-11 → 12-12 · 结论已于 fix8 收官。面向:系统 + 机制;数据/脚本映射见 §5。

## 1. 问题与度量

行为问题:qwen4-35b-a3b 调 `ask_user` 时漏写 `value` 字段(Validation failed 后自然重试才补上)。度量:贪心生成中 `ask_user` 调用参数含 `"value"` 的比例。

## 2. 数据构造的演进(每步都因上一步的失败而变)

1. **会话扫描**(`scan_askuser.py` → `scan2/3.py`):430 会话、763 个被标记调用、**104 个真漏 value**;全保真前缀(逐字 API 形状消息)回放可复现 slip(基线漏写率 23–44%)→ `field_test3.py`。
2. **同前缀正负对比**(fix5/6/6b:末点、options-span、turn-mean):**全平**。诊断:SNR 0–6dB、CV 0.31–0.36(低于随机)。**失败原因(结构性)**:同前缀 pos/neg 在分叉前不可能有差异——差异在分叉之后。
3. **自然重试对**(`mine_retry_pairs.py` → 21 对):坏调用 + `Validation failed` + 校正重试;分叉点 = 首字符差 = value 插入点。分叉点提取(`extract_fix7.py`,层 8–36):**SNR 12–16.6dB、CV 0.83–1.0、leave-one-session-out 1.0**——方向可分离且跨会话一致。
4. **但** shuffled-label CV 也 = **1.00**,且 `vcheck.py` 显示 `v·h` 在目标状态为负(门控反转)→ 可分离信号是**共模**("见过错误反馈"的整体状态移位),不是一个可写的低秩方向。翻转 v(`fix7f`)高功率裁决:41%→40%,平。
5. **fix8 三线终审**(见 §3)。

## 3. fix8 设计与结果

**单样本精确替换**:对每对取 `u_i = h⁺−h⁻`(原始未归一)、`v_i = h⁻/‖h⁻‖²` → `vᵀh⁻=1`,`h' = h⁻ + α(h⁺−h⁻)` 在目标状态是**精确插值**;α∈{0.5,1.0},层{12,28,36},全位置(`decode_only=false`,自门控机制本身在被测)。

| 证据线 | 设计 | 结果 |
|---|---|---|
| 行为 | 21 对贪心生成,value-key 计数 | OFF 0/21;ON ≤1/21 |
| 行为·教师过滤 | 只用教师稳定产 value 的 13 对 | ON ≤1/13(排除"教师脏"混杂) |
| 谱 | 配对差分 SVD(`svd_diff.py`) | 谱平:90% 能量需 13–17/21 维;共模占比 0.61–0.96 → **rank-K 闭式否决** |
| 因果 | E1 η 协议(fork 头部分布) | 单 token η≈0.01–0.09(n≤3);**TV-over-top-k:n=9,中位 0.0** |

**决策矩阵**:均值方向可分类但是共模 ✗;剂量扫描平 ✗;单样本精确替换不翻 ✗;低秩结构无 ✗ → **该习惯不在 rank-1/低秩线性残差编辑的表达域内**。

**因果解读**:E1 证明方向对读出层有因果作用但量级为教师差距的 ~0–9%(中位零)——不是"方向不上游",而是"作用太小且是宽带扰动"。与谱线、行为线互证。

**已排除混杂**:教师信号脏(教师过滤)、剂量不足(扫描)、位置污染(decode_only 设计审查 + 用户文本变体)、度量面错位(η 三变体:用户文本 horizon、真 fork horizon、单 token vs TV)。

## 4. 结论边界与出路

- **证明的命题**:"这一组低秩线性映射没有产生稳定的行为改善"。**不**等于"残差干预不可达"。
- 机制:残差流公共分量使门控非选择性(见 01 文档 §6);差异信号是共模 + 高维个体成分。
- 对症排序:**解码约束 > harness 重试 > 微调**;残差移植至多弱效应。
- 若重启此线:数据侧(更多对、更干净教师、只在教师阳性的分叉状态提取)、或 E4 验证深度依赖假设、或换习惯(可低秩者)。

## 4.5 stride bug 污染与重跑(2026-12-13)

复现情感线时发现 `cvec_rank1_kernel` 的 per_stream 层步长错误(`n` 应为 `hc*n`),使 **qwen4 上所有 rank1_proj 注入精确 no-op**——本实验线的注入侧结果因此一度全部无效(f6b4f1c82 修复)。

修复后重跑关键注入实验:
- **单样本精确替换(21 对,层 12/28/36,α 0.5/1.0)**:OFF 1/21、ON ≤1/21、teacher 13/21 —— **仍平**。写入确认生效(sanity:输出与 OFF 不同),故 null 结果不是 stride bug 假象。
- **sanity**:rank1 情感向量在 5e-4/2e-3 即致早停/退化 —— rank1 门控路径在 qwen4 上仍失准(s 待复标),与情感线 add 路径的可用性对照明确。
- **剂量段重跑(fix7a,修复后)**:0.002 → OFF 5/31(16%) vs ON 8/36(22%);0.02 → OFF 8/35(23%) vs ON 15/34(**44%**)——均值方向注入随剂量**加重**漏写。决策矩阵最后一格填上:注入不仅修不好,还有害。
- **符号对照(fix7aneg,u 翻转)**:0.02 → OFF 9/32(28%) vs ON 11/35(31%),平。原方向有害、翻转方向中性 ⇒ 不是符号错误;u 编码的是"见过错误反馈"的共模移位,注入即把状态摇离原轨迹。
- **修复后 fork 状态 η 重跑(latent_generate 前的 /v1/latent + latent_logits)**:TV 恢复率中位 L12 0.12 / L28 0.22 / L36 0.016(n=8),单 token η 中位 0.18 / 0.63 / 0.31(n=2)——注入在决策点产生真实、分层的因果移动(修复前全 0)。恢复是部分的(~20%),与行为全平不矛盾:首 token 的部分移动要在完整续写里坚持才翻行为。
- **服务器新增 `latent_generate=N`**:_latent 渲染态(尊重尾随 assistant)上续写 N token 并返回文本,用于"半截调用补全"实验(continuation_test.py)。
- **半截补全行为实验(continuation_test, 13 对)**:OFF 0/13、ON@0.3 0/13、ON@1.0 0/13——正确的半截状态下,注入也没能把前 12 token 推向 value。与 η 的部分恢复(12–22% TV)合读:写入移动了分布但幅度不足以改变早延续写。
- **速度审计(首版,后修正见下)**:曾记为 latent 预填充 363 tok/s vs chat 2072(5.7×)+ `0 reused`。
- **速度审计(修正版,2026-12-13 复测)**:① 对话缓存对 latent 路径**有**检查点前缀复用(新后缀请求复用 2756/2768),旧读数系冷缓存+字段误读;② 同 prompt 冷缓存:latent 1489 vs chat 2463 tok/s(1.66×,非 5.7×);③ 真正的实验链路大头是**请求携带 taps 时解码被拖慢 4.3×**(带 taps 11.4 vs 不带 48.7 tok/s,与租约无关)——续写/生成请求根本不需要 taps,实验脚本已改为生成请求不带 taps(`onpolicy_native_test.py`),续写提速 ~4×。

**分析侧结论不受污染影响**(SNR/CV、共模、SVD 谱均不经过注入路径);注入侧结论在健康引擎上复核后保持:该习惯不在 rank-1 低秩线性编辑的表达域内。

## 4.6 on-policy 分叉注入(E3 门控,2026-12-13 收尾)

用户要求把注入放到**活生成流的分叉步**上。为此引擎新增 E3 解码步窗口门控(`decode_from`/`decode_to`,左闭右开 `[from, to)`,`to<0` 开放,提交 `765258a9f`),server 透传 + `latent_generate` 返回 `gen_ids`/`gen_chunks`(提交 `52b605362`)。实验链 `onpolicy_gate_test.py` → `onpolicy_native_test.py` → `slip_rate*.py`。

**门控机制验证**(latent 路径,temp 0,精确匹配):空窗口 `[1,0)` 与远未来窗口 `[1e6,∞)` 的输出与 OFF 逐字相同——窗口语义正确、非激活即无写入。chat 路径的精确匹配 sanity 不可靠(temp 0 跨请求因对话缓存数值噪声不逐字复现,对照实验已证),但写入存在性在 chat 路径有独立证据(stride 修复后 sanity、scale 10 下 arguments 差异)。

**新发现的引擎缺口**:latent_generate 的续写循环**绕过 cvec steer**(scale 10 下续写与 OFF 逐字相同;chat 路径同 scale 有写入)。因此本轮所有经 latent 续写的 ON 侧读数(半截补全 0/13、native-cut 注入侧)实际测的是 no-op 路径,作废;OFF 侧结论不受影响。记为待修引擎项(latent 续写应走与 chat 相同的 steer 钩子)。

1. **两阶段对齐不可行(temp>0)**:同 seed 跨请求不逐字复现(对话缓存/数值路径),对照(窗口永不激活)≠ OFF,两阶段对齐作废。
2. **原生字节 prefill 不构成分叉态**:用 `gen_chunks`(引擎同款 tokenizer 逐 token 块,536=536 精确对齐)把 OFF 轮真实发射在 fork 字符处切断,`latent_ids` 预填充原生前缀续写——OFF 续写即脱离原生流(生成另一种 question 格式)。与 cvec 无关的第三次独立确认:mid-argument 状态只存在于活解码流,任何 prefill 重建失败。
3. **on-policy 行为扫(chat 路径重测,6 seed × temp 0.8)**:scale 1.0 → OFF 1/3 漏写 vs ON **4/6**(加重);scale 3.0 → OFF 3/4 vs ON 3/6(平/加重)。与离线剂量线方向一致。

**收尾结论**:ask_user 漏写习惯的修复线在表达域(rank-1/低秩线性残差编辑)、剂量(随剂量加重)、符号(非符号错误)、状态可构造性(prefill 三次失败)、on-policy 行为(注入加重或平)五个维度全部阴性,线关闭。遗留正向资产:E3 门控(通用解码期窗口,语义已验)、`gen_ids`/`gen_chunks`、以及"latent 续写绕过 steer"这一待修引擎缺口。

## 5. 数据与脚本映射

| 文件 | 内容 |
|---|---|
| `data/retry_pairs.json` | 21 个自然重试对(history/bad/retry/c0/err/file) |
| `data/fix7_feats.json` | 分叉点提取特征(21 对 × 层 8–36,h⁺/h⁻/off) |
| `data/askuser_trajs2/3.json` | 会话扫描中间产物(锚、fork 案例) |
| `data/fix8_single_results.json` / `fix8_eta_results.json` | 行为/η 结果 |
| `logs/fix8*.log` | 全量、教师过滤、η v1–v3 运行日志 |
| `experiments/scan*.py, mine_retry_pairs.py, extract_fix7.py, solve_fix7.py, cv_check_fix7.py, vcheck.py, flip_v.py, dose_test.py, field_test*.py, build_fix*.py` | 实验线全部脚本 |
| `experiments/fix8_single.py, fix8_eta.py, svd_diff.py` | fix8 三线 |
| `experiments/patch_e1*.py` | E1 引擎/server 补丁(含死路记录) |

引擎侧提交:`cb95ddb0a`(E2)、`a67336619`(E1);更早的 UI/求解/导出链见 `00-architecture.md` §6。