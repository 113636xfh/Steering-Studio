# Steering 工作记录

## 2026-12-14 / 01 立项与合并
- 查阅 docs/00–04、Flash README、Qwen4 新方案 §6、远程 ft HEAD 52b605362。历史 fix8 受 hc 层步长影响，修复后单样本仍 ≤1/21；latent_generate ON 结果因疑似旁路无效。旧 Self/Favor L30 cos 0.913。历史系数禁止直接搬用。
- 新疑点：engine/src/plugins/cvec_studio_plugin.cpp:346 写 [layer,k,hc,n]，engine/src/kernels/cuda/cvec.cu:100 后按 k*n 取 u/v，预期 k*row_stride。仅源码检查，待验证。
- 8100 /v1/models 已确认 Qwen4，GET /v1/cvec 返回 not found，不能据此推断状态。8101 无监听但 /dev/shm/strata-cvec-active-8101.json 为 enabled=true, v1 rank1_proj，启动前先备份并隔离。GPU0 16113MiB，1/2 空，3 视觉占 1323MiB。Pi 本地 strata provider 已安装，未测推理。
- python tools/import_legacy.py 从日期子仓库及 Flash 导入 37→34 个文件，逐文件哈希匹配。git bundle verify archive/qwen4.bundle 成功，main fa43060。原目录保留。历史脚本带旧绝对路径，仅作归档。
- 用户修订：BlueFish 允许提示词承载设定，见 configs/bluefish.txt。四组消融见 PLAN.md。
## 2026-12-14 / 02 E5 修复与测试实例
- ft 7e91b48f8。CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build-cuda12/cvec_parity。原四流多秩最大误差 431/1000/1250，修正 u/v k*row_stride。另两项失败源于测试硬编码 Flash 几何，改为 kCompiledGeometry 后广播及四流 rank1–4 全过，最大误差 0.000136。ninja -C build-cuda12 -j2 cvec_parity strata 已重链。
- 8101 无监听时将 /dev/shm/strata-cvec-active-8101.json 移至 ~/strata/steering-run/old8101.json，停服后可原路恢复。以 /tmp/ft-gpu12-8101.json 为基线，设备 1,2,3，分层 14,29，预留 1536 MiB，prefill 2048。ft 下 CUDA_VISIBLE_DEVICES=1,2,3 ../.venv/bin/python -u terminal/serve/server.py --engine strata --config ~/strata/steering-run/test.json --host 127.0.0.1 --port 8101，PID 2953661，日志同目录 server.log 和 engine.log。仅在确认 PID 命令行和端口匹配后终止测试进程。
- 8101 ready，算术 17×23=391，smoke.json，40 输入/37 输出，草稿接受 27/27，仅冒烟，不作为吞吐基准。GPU 0/1/2/3 分别 16113/9355/10669/12655 MiB。8100 首次极短 OK 请求异常拒答，中文评测设计任务正常返回，助手输出需抽查。tools/e5_chat.py 已部署至 E5 ~/strata/steering-run，stdin 输入，--port 8100 用助手，8101 用实验模型。
## 2026-12-14 / 03 双路由与系数修复
- ft 62324b141。新发现严重错误，C++ jnum(it, 1) 把整个对象当数字，所有带 spec 的 item.scale 都按 1；geometry 同类问题。已按字段解码。此前 spec 剂量和符号结论需重验，不能据此说小剂量必崩。旧 Python 漏传 decode_from/to，已透传。CUDA debug 读设备指针也已修正。每层限制四项。
- 8101 PID 2962228，~/strata/steering-run/reload.sh 仅操作测试进程。新入口 /steering/v1/{models,chat/completions,latent}，管理 POST /v1/cvec 带 version=2,mode=project；旧 rank1_proj 内部格式兼容。/v1/cvec/studio/default 接受 enabled。每次更换栈后重新选择默认。UI 已加复制及切换。22 个 unittest、cvec_parity 和 node --check 通过。尚缺浏览器、并发、重启、解码窗口专项验证。
- logs/steering/probe.log。相同输入 OFF、0、+1、-1 交错；默认输出稳定，+1 退化、-1 变化；默认切换可复现 -1。latent.log 的三种 backend 在 +1 均改变前14 token，零强度不变，不能据此证明仅续写阶段已生效。测试前后自动关闭。关闭性能计时配置，1532 token prefill 从 1860/1939 到 1769/1858，解码小幅变化，样本太少不作最优判断。
- E5 ~/strata/steering-run 内 writesamples.py PID 2964874 在 8100 生成 5 类样本，pairs/*.json 存档，samples.log 记录失败；features.py 在 8101 显式关闭干预提取末 token，按哈希断点复用。脚本保存在 experiments/steering。
## 2026-12-14 / 04 顺序、多秩、限幅与实验
- ft f80f242f5。默认 parallel，可设 sequential=true，每个方向读取前序增量。max_rel 对每个 token 每条流的合计写入限幅，0 禁用。窗口此前只在 layer.cpp 测 host 状态，verify 跳过且会漏 folded write，现按 GPU 动态窗口及行偏移判断，定时模式跳过合并首窗和流水草稿。核对边界还需实测。23 个 Python 单测通过，cvec_parity 含顺序、偏移和限幅通过。构建成功。
- 8101 新 PID 2976376。E5 ~/strata/steering-run/series.sh PID 2976380 依次执行 window_test.py、evaluate.py、ask.py，失败停在对应日志。每个实验退出清空向量。共用 8101 时不要另起更换向量的任务。
- 早期小样本拟合见 fit.log，四流逐流读取，P95 相对扰动 0.002 为末位置/旧段平均估计，非生成全轨迹。fit.py 重新执行会纳入新样本，先保留当前工件。当前均值读取近似固定方向，contrast 另作对照。
- fold.py 使用真实 BF16 pack 层 25/29/31/33 的 hc_attn_down 和 hc_attn_inject，对线性输入做四流 rank1 转矩阵 rank4，GGUF 读回相同。8 矩阵随机输入相对增量误差 ≤3.14e-8。仅验证线性输入点，不能跨 RMSNorm 推断完整模型等价，未验证加载器兼容。
## 2026-12-14 / 05 小样本对照
- 实机 latent_generate 40 token，窗口 [0,0)、[1000,∞) 与 OFF 相同，全开首个 token 即不同，[12,20) 在第 13（从 0 计）步首差。见 window.log。早期文档的否定结论只适用于当时条件。
- 8100 生成 60 批人格对话，52 批 JSON 可用，未通过的 8 批丢弃。datasets/steering/pairs 是合成候选，存在虚构共同经历等问题，不视为人工金标。另生成五档 22 批，13 批格式合格，初筛后 32 组，training-levels.json。首批 22 组，第二批 18 组。时间紧时优先查 E5 results 和 *.log。
- Pi 本机 @eko24ive/pi-ask 1.2.0，schema.mjs 从本机类型定义构造近似 Schema，value 和 label 均要求。首次简化工具定义 7 个留出前缀，OFF/rank1 均 4 完整、3 未调用，rank2/4 各新增一例漏写。按真实描述复测 OFF/rank1/rank4 完整数 3/4/5，各组均无缺 value，因此不能宣称修复。forced.log 专测强制选择工具。生成返回的工具调用未执行。
- 早期人格测试只调向量时差异小，prompt 负责大肥鱼身份。进一步以相同问题对比系统指令，取末位上下文方向，并分 4–34 偶数层和 20–35 层两组。E 组均用通用去旁白短提示，鱼另有身份。judge.log 为 8100 同模型匿名打分，4 题仅作筛选。Closeness 的首轮五档不单调，ordinal.py 正在测试 32 组五档回复 span 方向。后续脚本 later.sh PID 2996273 等待 O100 完结才开始 refresh、focused。切勿并发改栈。
- 本机 SSH 转发组合命令被策略拦截，改用 Edge 直接加载所改 JS/CSS、模拟 HTTP，真实 API 由 E5 独立测试。首测发现旧 CSS 隐藏对比结果且 390px 溢出，修正后 390 和 1280 都能看到结果且无横向溢出。工具 tools/ui_smoke.py 使用 TEMP/steering-ui-8101 中的静态资源。

## 06 运行时回归和人格筛选
- ft 76b76e528 已提交。archive/steering-ft.bundle 为 Strata 增量包，需在有 52b605362 的 Strata 仓库验证和导入。服务相关 unittest 共 505 项通过，151.987 秒。CUDA parity 通过。acceptance2.log 覆盖 6 个并发请求隔离、应用至默认与撤销、求解、rank 4 接受与 5 拒绝、导出、数学问答。window.log 显示 [12,20) 首次差异在 13。前端 Edge 模拟接口测 390、1280，真实 HTTP 单独测试。
- Python tools/audit_pilots.py 核对历史合并文件、11 个试验向量以及 71 个配置 417 条输出。GPU0 8100 作匿名打分，非独立人工评测。4 题筛选中陪伴 3.5→4.25，重力 2.75→4.25，三方向压缩前鱼 2.5→3.75，傲娇 3.25→4.25。不能外推到压缩版。longrun.jsonl 为五组各 20 轮和六组各八道保护题，保护题 48/48。重力末轮选择前后矛盾，傲娇曾将数字写成汉字。普通文学题原模已回答，RefusalControl 尚无可靠增益。
- GPU0 合成的五档数据筛为 32 组。D 组 13 题（含 8 新题），f=(档位-50)/50，Ordinal、Favor、Companion_span 系数为 10f、5f、10min(f,0)，max_rel=.03。judge4.log 得 1.54/2.85/3.46/4.08/4.00，均值的 Spearman 为 0.9。顶部饱和，第三方向占用额外 rank，未作为通用双方向滑条发布。
- Pi 真实 ask_user schema 自然调用合格 3/7、4/7、5/7（OFF、rank1、rank4），强制调用 11/11、8/11（OFF、rank4）。窗口 10..180、±0.05 均与原模 3/7 持平。no_call 指未解析出目标工具，含其他工具。尚不能推荐默认启用。全程未执行生成的调用。

## 07 扩展权重投影
- 老版 BlueFish-linear-input.gguf 是 4 层共 8 个 HC 矩阵的试验。新 BlueFish-branches-r4.gguf 用同一份早期 BlueFish.npz 以便比较，与双方向人格预设不同。复现和限制见 docs/WEIGHTS.md。严禁将派生 dense 文件替换完整模型。

## 08 浮点热加载
用户修订优先，禁止运行时合入 Q8，离线固化仅在 BF16 母版合并后重新量化。第 07 阶段旧的派生文件已删除，test.json 与原配置逐字相同，恢复后四题输出也逐字相同。旧回滚脚本归档步骤的 shell 位置参数作用域错误已处理，旧流程退出使用。
- ft 010c21b43，增量包更新。E5 8101 进程 3298220，当前已卸载。CUDA parity 全过，修改后服务相关 28 项通过，Edge 模拟接口测试两种宽度和共享专家提交通过。505 项是此前回归数。hot.log 与 hot_shared.log 详见 WEIGHTS.md。GPU0 服务未重启。

## 09 持续回归与试验收尾
- ft 2916cb955 修复 QKV 行宽、补单 token 旁路和好感度双方向插值，eca46e63a 对齐页面预设提示与限幅，增量包已更新验证。长提示触发的 branch LoRA geometry 崩溃已复现修复。初次直接删除 --spec 启动失败，查原生权重约束后只移除 MTP，plain-hot 和 plain-shared 两组通过。恢复 test.json、MTP 和默认路由，8101 PID 3321667，未更改 8100。
- R 组共 160 条，匿名评分 80 次中 1 次无效。F 组及陪伴复测、Benign 和 Game 对照、Pi 第二个 seed、成熟陪伴 12 题、五档组合 40 项、长输入三次切换均已完成。评分和限制见 docs/ACCEPTANCE.md。Mature 和 Benign 已回读实机逐字比对首题。真实服务测试 506 项通过，152.078 秒。UI 另以模拟接口测五档、共享专家提交、手机和桌面宽度。
- tools/steering.py 修复完整 JSON 请求重复 mode 以及 LoRA 误加 max_rel 的问题，增加 preset 与 lora 调用。档位从 CLI 实测五档通过。pi_check.mjs 仅生成并验证可选补丁。原路径未打补丁。工件合计 16 个预设组件，102 组 765 条 results 输出，另有 longrun 和 combo 记录。
## 10 文件化与页面重排
- ft 9d2f5c61e。当前以 docs/GGUF.md 为准。插件与九个实验文件分开发。8101 使用独立目录 ~/strata/steering-run/library，重启时不自动加载预设。保留旧实验目录，移除网页内置预设和文件名判断。
- 旧页面当前两项 BlueFish 在相同系统提示下会让两边都叫老大。复测 4 题 × 有无人设，两侧 6 组开放题均不同，2 组算术相同。新版默认无提示对比，另有仅右侧加人设、两侧都加人设。用 Edge 真页面实测 BlueFish.gguf，问题“我回来了。”，352 / 48 字，分组下载 2628548 字节，叠加好感度 75 成功，已卸载。1280 和 390 宽度无横向溢出。
- 实机 group_test.py 验证三对样本求解、保持 OFF、下载、回传、另存三项组、加载、算术 200、卸载。测试临时文件已清理。九个文件用独立 GGUFReader 打开并校验两地 SHA256。服务回归 506 项通过，新增分组用例后插件专项 25 项通过。tools/ui_smoke.py 覆盖三种提示、线性目标、五档及两套层网格隔离。
