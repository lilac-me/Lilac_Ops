# 原生 Ascend Profile 采集与验收

- 对已有 profile，先确认 rank、step、shape 和 PMU。设备 shape 可在 `COMPUTE_TASK_INFO` 查到，PipeUtilization 可在 `TASK_PMU_INFO` 按 `globalTaskId` 关联。单独的 trace JSON 可能只有设备调度字段及 Host shape。
- CANN 解析结束后保留整个 `ASCEND_PROFILER_OUTPUT`，包括产物中的其它 CSV 和 JSON。Merlin worker 请求 JSON 使用运行中的 job_run_id、trial_id、pod_name；`--profile-root` 指向只包含一个对应 rank 完整输出目录的采样窗口。确认原生导出完成再传输。
- 归档校验涵盖源和本地每个文件的 SHA-256。可以直接在 Insight 导入完整本地目录或原生 DB。FlashAttention 反向 shape/PMU 可用下方抽检脚本确认。
- Qwen4 32 卡测试采 rank 0 step 11，1 个 active step。模板的训练窗口、profiler warmup/active 以真实 `step_trace_time.csv` 为准。无 profiler 对照用 20 个 step 的第 11–20 步，合成数据每个窗口有 10,485,760 个物理 token 和 5,202,240 个 supervised token。

## 跨领域复扫实例

Qwen4 35B-A3B、32×910C、32K 的初始 35.107 s/step，经 Ulysses=2 与 HCCL 零拷贝降到 25.178 s/step。固定 K/V、任务队列 2、PLE 展开组合为 22.961 s/step。后续在匹配工作量下依次测得 PLE 接收 Sort 22.344 s/step、SP=1 原 swap 16.675 s/step、PLE 发送 Sort 16.152 s/step。再复用 checkpoint 路由为 16.239 s/step，复采证实少两次 collective。单轮合成输入结果用于归因，数值等价和独立重复需另行验证。

从本 skill 源目录调用：

```bash
python3 scripts/export-profile.py --request worker.json --rank 0 \
  --profile-root /remote/path/to/window --output profile-rank0.tar.gz --work-dir work
python3 scripts/analyze_collective_exposure.py ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db \
  --scan-kernels > native-profile-scan.json
python3 scripts/check-attention-kernel.py ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_0.db
```

## 扫描结果的使用

- `hotspots` 保留实际输入输出 shape、dtype、format、task type 和 block 数分桶。 `kernel_families` 按 DB 中相同设备 kernel 全名跨 shape 合并，报告总桶数与排名前三的形态。组内按设备时间区间并集算时间，再扣与通信并集的交叠量。 `event_ms` 仍是逐事件累计。
- `hosts` 用设备 connection ID 通过 `CONNECTION_IDS → PYTORCH_API` 找 Host 锚点，再检查同一线程内完整包含锚点的 CPU 区间。输出 Host operator、父算子、代表性调用链与 connection ID，按每个设备事件计数。可沿 `sample_host_chain` 识别 `fsdp::chunk_cat`、`_GatherBackward` 或 `ReduceLoss` 等上游调用。
- `unmatched`、`anchor_only`、`ambiguous` 表示关联不完整。多个 Host 调用组共享同一 kernel family 时，按组找真实源码与候选。用单 rank 区间和 Host 链建立假设，跨 rank 到达、真实源码 dispatch 与性能收益仍需相应证据。
