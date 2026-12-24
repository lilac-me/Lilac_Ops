# AgentLoop Inference Optimization V4

本目录只处理 **vLLM-Ascend 推理整网优化**。唯一入口是 [agentloop-infer-opt](skills/agentloop-infer-opt/SKILL.md)，系统配置探索见 [agentloop-infer-system-opt](skills/inference-model-skills/system-optimization/agentloop-infer-system-opt/SKILL.md)，决策与验收遵循 [优化原则](skills/agentloop-optimization-principles/SKILL.md) 及 [V3 动态调度](docs/v3-adaptive-pool.md)。

## V4 多轮入口

按 [V4 接入说明](docs/v4-inference.md) 准备可信的运行、采集、探测和 Worker 命令。使用 optimization_loop.py 编排 A/A、阶段分析、可选的模型提案、复测和恢复。先 dry-run，使用隔离服务。沿用同一账本，最终以初始版与保留版的直接测量为准。遇到 FINAL_REVIEW_REQUIRED 不发布，遇到 QUARANTINED 先核实设备和账本。只有明确提供的现场命令才可执行。没有多轮适配时保留原有单轮入口。

## 决策与验收

1. **确定配置并建基线**：固定模型/精度、真实负载、实际资源与拓扑、SLO；无 profiler 的 AISBench 基线。
2. **主动审视基线。** 用户锁定的约束不变，已有切分、图、多流、调度等配置可以质疑。证据相当时按并行 → 下发 → 图 → 计算 → 通信 → PD → 池化 → 投机选点。有明确瓶颈可直接跳转、回访或扩展，无须逐项上机。必要时调用**实际安装并核实版本**的 CANNBot `model-infer-parallel-analysis/impl`、`model-infer-graph-mode`、`model-infer-multi-stream` 和 `model-infer-perf-breakdown` 原子能力。不能嵌套第二个全局 SOTA workflow，也不能把尚未安装/验证的上游能力称为已执行。
3. **冻结真实执行形态**：选定当前系统配置后收集 prefill/decode/mixed 的调度证据、各 rank/shape/dtype/layout/调用次数和 source-map；按证据和授权预算挑选独立任务，各领域都可有多个 Worker，不设固定 Top-K。缺证据则只选已可执行者，不凑数。
4. **多 DeepSeek/CANNBot Worker 并行探索**：用 adaptive_pool.py 按领域、队列积压和设备空闲调整并发。每个 Worker 一个假设、独立目录/会话。有关联的变更可走[多步探索](docs/v3-adaptive-pool.md#多步探索)。允许中间性能回退，精度、工作量、资源与硬性 SLO 不放宽，只有最终组合能进入正式验收。算子使用原版 `triton-op-generator` 或 `tilelang2ascendc-ops-generator`；原版 Verify 全量精度通过后才能 Benchmark。启动 Worker 不等于取得精度/性能收益。GPU/NPU 资源槽须由实际 wrapper/调度器强制隔离；没有硬隔离就串行测量，避免压测互扰。
5. **独立验证，串行整网验收**：所有候选先独立验证。`serial_acceptance.py` 只管理状态/凭据；唯一整网 Writer 逐个接入当前 incumbent 按冻结负载与验收协议做 AISBench 对照：精度、主指标和保护指标全过且收益超过实测波动才 ACCEPT；否则恢复 incumbent，局部有效者另存，不进入默认组合。失败回滚确认后才开始下一个候选。接受后其他候选需基于最新版本检查兼容性/重新验证；不要求无条件重新生成。
6. **更新热点与收尾**：记录原版/候选证据、逐次增量与最终相对初始基线的实测收益；沿用同一账本，停滞时按[收敛状态](docs/v3-adaptive-pool.md#默认路径与停止条件)换方向或停止。达到用户边界后归档、清理当前实验。

## 当前代码边界

- `adaptive_pool.py` 按显式任务清单调度，propose、compile 不持设备，verify 按需占槽，整网独占全部槽，只使用已核验的分阶段适配器。未接入时沿用 V2，禁止伪造命令和结果。
- `trial_runner.py` 调用可信适配器并校验实测 AISBench 原始配对文件。验收中异常用 abort 后实际恢复，恢复未确认或进程残留时停止派发。执行形态变化后先重新采集。

- `dispatch_operator_batch.py` 已支持已审核任务的有限并发**CLI 派发**，但不会自行申请/隔离 NPU、安装 CANNBot、验证精度或应用补丁。
- `serial_acceptance.py` 已支持单 Writer 状态、增量 ACCEPT、回滚凭据和 Parent/Contract 校验，但不会自动接入模型、启动 AISBench 或实际执行回滚。
- CANNBot 系统优化原子能力当前是调用规范，不是已复制进仓库的可运行实现。缺少上游 Skill/输入时必须报告。
- 单任务 `dispatch_operator_tasks.py` 保留兼容入口；**不得把其单任务限制误读为 V3 全局只能优化一个算子**。
- 数值/性能标准、reference、工作量、shape 或计时方式不得为追求通过/提速而修改；训练 Step/Loss 流程不适用。

## 安装与验证

同一目标工程需要分别初始化原版 CANNBot 的 **Triton** 与 **Ascend C** 两个插件，之后执行 **AgentLoop 自身的第三次 init**。不要把这三步混为一谈。最新路径、参数和插件支持方式以实际 checkout 的 `bash init.sh --help` 为准，完整示例见 [V3 安装与实机说明](docs/v3-adaptive-pool.md)。

启动前检查 `README.md` 和主 Skill。配置/网络/资源不足时记录阻断原因，不凭猜测修改启动参数或凭据。已固定的源码提交与新的分支 HEAD 需要分别记录，避免把不同 SHA 的结果混成同一批实验。
