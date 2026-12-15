# AgentLoop Training Optimization

训练调优统一从 [agentloop-train-opt](skills/agentloop-train-opt/SKILL.md) 开始，按其阶段读取 [优化总原则](skills/agentloop-optimization-principles/SKILL.md)、定量分析和适用的领域 Skill。先确保真实训练可以完成更新且显存有余量，再联合核对并行布局。每个可行布局按本次采集重新评审计算、通信和 Free。系统调优后自动进入计算复扫，无需用户点名热点。

单个算子或融合事务使用既有 CANNBot 语言路由、精度和集成契约。并行、显存、下发和通信由各自的 Skill 执行，兼容候选在总入口做组合复测。有效收益依据 [整网验收](docs/e2e-acceptance.md) 的可比 workload、真实主指标、精度及保护指标判定。
