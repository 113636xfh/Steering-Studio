# 引擎链路设计:从 latent 读出到控制向量施加

> 面向:系统 + 机制。代码锚点以 `feat/cvec-studio` @ 2026-12-12 为准。

## 1. 整条链路

```
行为问题 → 样本/轨迹 → /v1/latent 读出(残差行) → 求解(白化/方向) → 运行时 spec → cvec 内核施加 → 生成
                                    ↑                                          ↓
                                    └── E1: latent_logits=K 暴露决策点头部分布 ←┘ (闭环验证)
```

读出与施加共用同一引擎状态机(prefill/decode、KV/GDN、spec 热切换),因此"提取时看到的状态"与"施加时作用的状态"是同一个对象——这是因果解释成立的前提。

## 2. 接口能力探针(设计依据)

| 能力 | 现状 | 对设计的影响 |
|---|---|---|
| `mode: add / project / rank1_proj` | 引擎原生支持(`--cvec-mode`) | rank-K 不需要新内核 |
| chat 尾随 assistant | **静默丢弃**(不支持 prefill) | 无法用 chat 做教师强制 margin |
| `/v1/latent` 尾随 assistant | **尊重** | fork 点状态可用 assistant 截断构造 |
| cvec 位置控制 | 无(逐行全位置) | → E2 可选门控 |
| chat logprobs | 只覆盖 content/reasoning,**不暴露工具调用 token** | 行为度量只能靠生成文本;→ E1 |
| latent 请求 `max_new=1` | 是(生成 1 个 token) | **head 必然运行过**——E1 的事实基础 |

## 3. E2:位置受限写入(可选,默认关)

**动机**:单样本精确替换公式 `h' = h⁻ + s(h⁺−h⁻)` 只在目标位置严格成立;prefill 各行被写入会污染学生状态。
**设计**:`session_token`(decode 单行路径)进出拨运行时标志;`layer.cpp` 施加条件加 `pos_ok()`;spec 字段 `decode_only`。**默认 false = 全位置**(主线行为不变,自门控负责不扰无关上下文)。
**实现**(提交 `cb95ddb0a`):
- `cvec.hpp`:`Cvec{decode_only, in_decode, pos_ok()}` + mutator `cvec_set_decode_only/in_decode`(全局 `cvec()` 返回 const 引用,不能直接改字段——第一个编译错误就是这)。
- `session.cpp`:`DecodeGuard` RAII 在 `session_token` 头尾拨 `in_decode`。
- `layer.cpp`:`steer = covers(layer) && pos_ok()`。
- 不动 prefill 循环、不动内核、不动会话状态机——这是最小手术面。

## 4. E1:latent 末行 head top-k(提交 `a67336619`)

**动机**:评审者要的"教师恢复率 η"= fork 决策点头部分布的学生→教师移动率。chat 的 logprobs 不暴露工具调用 token;唯一干净表面是**完整上下文 prefill 后的头行**。

**死路(记录以免重踩)**:在 prefill-only 路径末尾调 `ver.copy_logits(n-1)` 返回**零行**(全 −ln|V|)——latent 快速路径的 head 不物化,`head_mixed_` 为零。`copy_logits` 只在 head 跑过的窗口有值。

**正路**:复用 chat 的 LP 行机制——生成期 head 必然活着,引擎在 `T <id>` 后写 `LP <lp> id:lp …`;客户端收进请求级 `LPLines`(deque,元素为 `(token_id, line)` 元组)。server `_latent` 在 drain 后读 `svc.engine.lp_lines`,解析成 `logits_top: [[id, logprob], …]` 附进响应。
**接口**:`/v1/latent` + `latent_logits: K`(1..20,server 校验;sampling 走 legacy `logprobs=K` 键)。
**坑**:① LP 收集是 `(t, line)` 元组不是裸串;② `lp_lines` 会被下一请求替换,必须 drain 后立即读;③ 补丁插入的缩进必须取语句级而非续行级(dict 字面量、if 体都是重灾区)。

## 5. E3/E4 现状

- **E3(已交付,提交 `765258a9f` + server `52b605362`)**:两种含义都已覆盖——① rank-K:内核 mode-2 的 `kcap` 项早有,stack 即 rank-K,引擎零改动;② **解码步窗口门控**:`decode_from`/`decode_to` 把 steer 门控加上生成步索引窗口(`decode_to<0` 开放),`Cvec` 增 `dec_from/dec_to/cur_step` 与 `cvec_set_decode_range/cvec_set_cur_step`,`generate.cpp` 每步推 `produced_n`,plugin/server 透传。用途:向量只在生成的指定步区间激活(如分叉步之后)。
- **server 实验接口**:`latent_generate` 现返回 `gen_ids`(生成 token ids)与 `gen_chunks`(引擎同款 tokenizer 逐 token 解码块,与 `completion` 精确对齐),可把活发射在任意字符处切断再 prefill 原生字节。
- **E4 KV/GDN 状态手术**:未做;仅当 η 呈深度依赖(方向在浅层因果有效但行为不翻)时才值得启动。

## 6. 机制结论(与 02 文档互证)

残差流公共分量主导:`vᵀh` 门控在**所有状态**激活(非选择性),全位置写入是宽带扰动而非精确编辑。"自然门控不扰无关上下文"的设计假设在此模型上**不成立**——这是整个 ask_user 实验线全阴性的统一机制解释,也是 SVD 谱平、共模占比 0.6–0.96 的同一事实的另一面。