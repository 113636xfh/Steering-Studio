# Steering 接手入口

[新版 GGUF 与操作指南](docs/GGUF.md)

先读 docs/ACCEPTANCE.md，再读 PLAN.md、docs/WORKLOG.md、docs/WEIGHTS.md。研究归档在本机。E5 ~/strata/ft 的 feat/cvec-studio 为 9d2f5c61e，基线 52b605362，增量包 archive/steering-ft.bundle 已在 ft 验证。生产 custom/main 未动。GPU0 8100 原模助手、GPU3 视觉服务保持原样。

E5 ~/strata/steering-run 下 test.json 和 server.pid 对应 127.0.0.1:8101，实验 GPU 1/2/3。收尾 PID 3356296，原始 MTP 配置，动态栈 OFF，先看状态再执行，避免并发换栈。入口 python3 steering.py state。复现脚本见 experiments/steering，依赖 tools 下 e5_chat.py、steering.py 以及 E5 同级 ft 和 .venv。独立推理脚本会更换测试栈，nodraft_cycle.sh 还会重启 8101，不能在其他实验进行中运行。数据见 datasets/steering。原始敏感会话未新增到日志。

本机 python tools/audit_pilots.py 查哈希，python tools/paired_report.py 查成绩，python tools/test_steering.py 测客户端。node experiments/steering/pi_check.mjs 依赖本机 pi-ask。UI 测试所需 CSS 和 JS 来自 ft/terminal/serve/web，放在 TEMP/steering-ui-8101。服务接口见 docs/steering.openapi.json。

下一轮研究重点是新会话中真正漏 value 的配对样本、独立人工人格评分及更广保护集。Pi 补丁未装，模型效果与校验兜底分开。未验证项和不稳定项列在验收报告，不能据此宣称全部效果达标。
