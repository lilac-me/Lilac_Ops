# 原生 Ascend Profile 采集与验收

- 对已有 profile，先确认 rank、step、shape 和 PMU。设备 shape 可在 `COMPUTE_TASK_INFO` 查到，PipeUtilization 可在 `TASK_PMU_INFO` 按 `globalTaskId` 关联。单独的 trace JSON 可能只有设备调度字段及 Host shape。
- CANN 解析结束后保留整个 `ASCEND_PROFILER_OUTPUT`，包括产物中的其它 CSV 和 JSON。Merlin worker 请求 JSON 使用运行中的 job_run_id、trial_id、pod_name；`--profile-root` 指向只包含一个对应 rank 完整输出目录的采样窗口。确认原生导出完成再传输。
- 归档校验涵盖源和本地每个文件的 SHA-256。可以直接在 Insight 导入完整本地目录或原生 DB。不同架构用下方 --any-kernel 自动抽检真实 Cube 或 Vector 事件。指定 FlashAttention 反向时省略该参数。单事件抽检不能证明所有热点的 shape 和 PMU 都已覆盖。
从本 skill 源目录调用：

```bash
python3 scripts/export-profile.py --request worker.json --rank 0 \
  --profile-root /remote/path/to/window --output profile-rank0.tar.gz --work-dir work
python3 scripts/analyze_collective_exposure.py ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db \
  --scan-kernels > native-profile-scan.json
python3 scripts/check-attention-kernel.py ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db --any-kernel
```

## 扫描结果的使用

- 默认保留全部 family 和形态，`scan_coverage` 记录总数及是否截断。仅预览时可加 `--limit`，总入口用完整扫描，按需读取 JSON 子集。
- `hotspots` 保留实际输入输出 shape、dtype、format、task type 和 block 数分桶。 `kernel_families` 按 DB 中相同设备 kernel 全名跨 shape 合并，报告总桶数与排名前三的形态。组内按设备时间区间并集算时间，再扣与通信并集的交叠量。 `event_ms` 仍是逐事件累计。
- `hosts` 用设备 connection ID 通过 `CONNECTION_IDS → PYTORCH_API` 找 Host 锚点，再检查同一线程内完整包含锚点的 CPU 区间。输出 Host operator、父算子、代表性调用链与 connection ID，按每个设备事件计数。可沿 `sample_host_chain` 识别 `fsdp::chunk_cat`、`_GatherBackward` 或 `ReduceLoss` 等上游调用。
- `unmatched`、`anchor_only`、`ambiguous` 表示关联不完整。多个 Host 调用组共享同一 kernel family 时，按组找真实源码与候选。用单 rank 区间和 Host 链建立假设，跨 rank 到达、真实源码 dispatch 与性能收益仍需相应证据。

- 相同直接父算子在不同上层调用链会分别计数。family 的每个 Host 组提供全链与设备时间并集、扣除通信后的区间和 backward_context。后者仅提示反向上下文，需结合源码、重算开关、执行次数验证。同一前向实现若在两种上下文都出现，优先检查 checkpoint 是否重复执行该段逻辑。各组存在重叠时以整个 family 的并集为准。
