# 首个 case 的版本故障记录

仅在相同症状出现时查阅。以下是本次镜像/工具版本的实测记录，不是跨模型默认补丁。先核对当前版本和触发条件；原版 verify 与全量正确性要求仍按 [验收规则](../../../docs/infer-e2e-acceptance.md)，不得为当前候选放宽标准。

## AISBench 请求没有发出

先查所用版本的客户端实现。实测 AISBench `e215ba0074612d10fc3b6098a76fbcef6d2c4b2e` 的 BaseAPIModel 使用 `range(self.retry)`，`retry=1` 表示只尝试一次，`retry=0` 完全不发送请求；不能按其他库的“额外重试次数”语义设置。

## 原生算子加载与参考语义

950 镜像可能让 `enable_custom_op()` 返回 False，而服务通过显式加载扩展运行原生 AscendC 算子。独立评测应核对实际调用链，将相同 vendor 顺序的 `ASCEND_CUSTOM_OPP_PATH` 在 Python/NPU 初始化前设置好；事后设置会出现 tiling function does not exist。不要把加载环境缺失当作原算子不支持。只读取需要的非敏感环境字段，不导出完整进程环境。

独立 reference 也需在原算子上验证。此次 HcPre 上游测试沿用 HF32 round-toward-zero 注释，而 CANN 9.2.1 官方文档说明历史 NEAREST_ZERO 实际等价 NEAREST_AWAY。按实际 API 语义修正参考后，8 组输入32个输出全部通过；BF16输出逐位一致，FP32辅助输出最大绝对差1.371e-6。应保留原始失败、文档与代码依据、修正后回执，不降低阈值让错误参考通过。

## profiling 产物异常

部分镜像的 NPU profiler adapter 未调用 `profiler.step()`，或调用了但没有提供 callable `schedule`。torch_npu 在后者情况下 `record_steps=False`，导出没有 `ProfilerStep#` 和 `Step Id`。不能按 kernel 顺序编造 step，也不能删除契约要求。保留 WorkerProfiler 的 delay/max_iterations 控制，在 profiler 中提供持续 RECORD 的 callable schedule 并逐 worker iteration 调用 step；先用真机小测确认 CSV 的真实 Step Id、trace 的 ProfilerStep 范围、shape/stack/PipeUtilization，再启动新的采集实例。已创建的 profiler 对象不会因修改源码自动更新。`with_modules=False`，与 stack 配置分开；记录 profiler 补丁哈希。

此次 CANN 9.2.1 的一个 rank 在可选 `block_detail` 导出节点失败，但 `msprof --export` 仍退出0，留下末尾逗号截断的 JSON；同步重导及 `--clear=on` 均复现，不能只归因于读取竞态。使用安装包 `reports_sample_config.json` 的官方 `--reports` 入口，仅将 `json_process.block_detail` 设为 false，才导出1227287个完整 timeline 事件。任务内解析包装器让 CANN export 先完成 JSON 校验，再放行 timeline 读取；`analyse()` 会先清理旧派生结果，因此简单预导出后跳过 export 无效。恢复后逐 rank 的 Level1/Shape/Pipe/Step 契约通过，host/device/FRAMEWORK 原始文件哈希完全不变。保留过滤配置、失败日志和恢复回执，不修改安装包或伪造缺失事件。

大 trace 可用流式 JSON 解析提取所需事件。CANN 可能使用 `18446744073709551615` 作为无效 connection_id；`ijson` 的 `use_float=True` 会对这个合法 JSON 整数溢出。保留整数解析，必要时只对选中的 Decimal 时间值进行明确转换。

## CANNBot 计时字段

本次 pinned CANNBot 的 `msprof_perf_summary.py` 标准 compare 路径存在口径问题：生成的 wrapper 在采集窗口内运行 warmup+repeats 次，而 `_parse_msprof_duration()` 累加首份 op_summary 的所有计算行，没有丢弃预热或除以有效次数。因此该模式输出的 `ref_us` / `asc_us` 不能直接称为单次有效迭代延迟。quick 路径另有 run 拆分逻辑，二者不能仅凭相同字段名视为同一口径。保留实际命令、脚本哈希和原始 CSV，核对完整 kernel 序列及 active 次数后再给出单次耗时；无法可靠拆分时重新测量，不能按预计次数盲除。

标准 compare 默认在汇总后删除原始 PROF 目录，报告里的路径可能已失效。需要审计计时或分析瓶颈时显式使用当前脚本支持的 `--keep-prof`。完整模式每个 case 的每个实现采集7组指标加1次采样，进程启动成本很高；开发迭代与最终全指标诊断应区分，但全量正确性用例不因此省略。外层发现计时问题时先保留证据，不在内层测量进行中修改脚本或其输入。

## 启动日志与实际运行状态不一致

服务启动日志可能包含插件生效前、临时配置校验进程的告警。同一 MegaMoE 配置在早期日志报告关闭，后续实际设备 trace 却有 MegaMoE kernel；不能仅凭这类告警判断最终 worker 是否启用优化，更不能据此归因 batch 限制。保留启动参数、插件版本及最终实际执行证据。

模型专有的 Engram/dummy 初始化与输出重复性见 [dummy case 记录](dummy-performance.md#本-case-的模型与输出特例)。先用通用 [恢复流程](runtime-recovery.md) 处理症状，不必逐条重试本页所有补丁。
