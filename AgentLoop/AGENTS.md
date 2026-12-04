# AgentLoop Inference Optimization

本分支只处理推理系统，首个后端为 vLLM-Ascend。执行入口是 [agentloop-infer-opt](skills/agentloop-infer-opt/SKILL.md)，共同决策边界见 [优化原则](skills/agentloop-optimization-principles/SKILL.md)。脚本用法查 README，架构文档按需读取，不要求每轮重读全部材料。

- 默认先跑模型，按真实 prefill/decode/mixed 捞 Top 耗时算子和合法融合，一次交给原版 CANNBot 一个点。补齐派发输入就开工，不先做策略报告、全面关键路径分析或收益预测；受阻、验证失败或收益异常时再针对性分析。
- 数值实现由用户指定的模型调用原版 CANNBot `triton-op-generator` 或 `tilelang2ascendc-ops-generator`；复用原会话，不另造优化 skill，不干扰内层迭代。候选必须经该插件原版 verify skills 与配套 benchmark；精度全过再测性能，禁止修改标准、reference、用例或计时流程来制造通过/加速。
- 先验证精度和真实执行模式，再按 phase/shape/mode 保留正收益分支，其余回退。局部、阶段与整网分别记账；用同配置 AISBench 实测组合，不能拿局部收益冒充整网收益。详见 [验证与收益记录](docs/e2e-acceptance.md)。
- 资源/连接/解析异常按 [恢复流程](skills/agentloop-infer-opt/references/runtime-recovery.md) 在已有授权内处理；不干扰其他任务。达到用户探索边界后归档并停止本任务的扩展与恢复循环。

P0 聚焦算子闭环，其他系统领域保留规划，不调用训练 Step/Loss 或训练补丁流程。现有 `dispatch_operator_tasks.py` 每次显式派发一个任务，CLI 完成不等于验收；自动集成与通用服务回归仍由 Agent 按实际后端执行，只接入授权的隔离环境。
