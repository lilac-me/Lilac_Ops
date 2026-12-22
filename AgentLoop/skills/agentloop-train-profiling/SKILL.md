---
name: agentloop-train-profiling
description: This skill should be used when the user wants to collect or audit Ascend training traces, quantify compute, exposed communication and Free time, or rescan after an optimization.
---

# 训练性能定量分析

**每次采集先执行[单次 100 ms 排查规则](references/long-calls.md)。** 计算、逻辑通信和通信调度逐次检查，包含完全掩盖的调用与 AI CPU 回退。先看 `long_calls`，再读常规排名。

1. 固定 checkpoint、数据顺序、seed、精度、实际进程环境和有效工作量。每个方案先用无 profiler 的完整 optimizer step 建立端到端基准，记录 warmup、稳态窗口、全 rank 步时、物理及监督 token、loss/grad、峰值显存。并行参数有意变化时记录真实 mesh 和计数口径。
2. 另开 profile。优先训练框架原生 profiler，也可接 AgentLoop TrainingHook。设备热点用 Level1、Text、PipeUtilization、`record_shapes=True`；需要 Host 堆栈或 CANNBot 契约时开 `with_stack`。通用排查默认预热后采一个完整 optimizer step，配对通信或慢 rank 诊断再采同组 rank。CANNBot 整网模板的采样步数取模板及任务要求。用 `step_trace_time.csv` 确认真实采样范围。
3. 用 [区间分析脚本](scripts/analyze_collective_exposure.py) 的 `--scan-kernels` 生成一份报告，读取同目录的原生 Step CSV（如有），同时扫描 Free、collective 绝对与未掩盖耗时、算子 shape 桶、跨 shape family 与 Host 归因。原生 CSV 中 Stage 等于 Computing + Communication(Not Overlapped) + Free。多轨 Totals 可能重复计时。核对跨 shape 和同一 Host 链的流并发度与时间区间并集，区分真实重叠与多条流串行执行。将高位算子交给 [计算算子技能](../agentloop-train-compute/SKILL.md)。
4. 按 rank 原样归档完整 `ASCEND_PROFILER_OUTPUT`。核对原生 DB、`kernel_details.csv`、`step_trace_time.csv`、`trace_view.json`，抽查真实设备 kernel 的 shape、dtype、format 和 PMU。MindStudio Insight 导入整个目录或原生 DB。确认落盘及逐文件校验后再释放任务。
5. 交付一份可比较的基线及候选证据。每条候选写 rank/step、时间区间、Host/设备事件和源码位置，区分已证实原因与待补证据。优化后用相同口径重采，再交给对应领域。

原生扫描同时提取单步 PYTORCH_API 中分配、填充、优化器的调用区间，裁到步边界，合并跨线程重叠后与设备 Free 求交。host_memory 缺失或某组未观测到时保持未知。各组名称只提供关联线索，不能区分固定页和普通分配。根据 [Host 证据契约](../agentloop-train-opt/references/adapter.md#host-证据与复扫) 关联同轮池计数并对齐复采窗口。

[采集与命令参考](references/native-profile.md)。

[历史案例](references/qwen4-32k.md)只供非盲测复核。

长序列和多微批的单步采集可能超过数百 MiB。Merlin 导出单次超时默认 2400 秒，可用 AGENTLOOP_EXPORT_TIMEOUT_SECONDS 按实测链路调整。若并发传输超时，降低并发或逐 rank 重试，逐文件校验后才认定完整。临时文件不得作为验收包。
