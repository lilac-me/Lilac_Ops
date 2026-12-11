---
name: agentloop-infer-opt
description: AgentLoop V2：先优化 vLLM-Ascend 的并行、Graph 和多流配置，再按实测热点做算子优化和 AISBench 整网验收。
---

从本 skill 目录里的 [AgentLoop V2 推理工作流](references/AgentLoop/skills/agentloop-infer-opt/SKILL.md) 开始，按需读取它引用的文档和脚本。由现有 TraeX 承担外层编排，不运行用于注册 AgentLoop skill 的 `init.sh`，不用启动 Codex。系统/算子探索范围沿用本次任务；算子实现与验证仍用原版 CANNBot，独立设备槽不足时按上游工作流串行。

需要 CANNBot 专项分析或原版算子工具时，优先使用独立的 `cannbot-toolkit` 定位固定版本的原版入口；已有可用安装也可按原流程使用。不把上游整套模型优化工作流嵌套进 AgentLoop。

提交算力银行实验沿用已接入的提交能力；保留源 Trial 的缓存与产物。查状态和日志优先走 Merlin CLI；编译缓存放在任务内可写、支持文件锁的本地盘，NAS 用于保留实验结果。

上游分支：`agentloop-infer-opt-v2`；固定版本：`lilac-me/Lilac_Ops@efa7d6c51ca801a66f5f576b40c7201af81d071a`。
