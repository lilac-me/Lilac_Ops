# Qwen4 32K 通信归因与优化

## SP K/V 与 small-message AllReduce

大块 32-rank BF16 AllGather 的主要桶总计 2.765 s，其中 0.715 s 不与计算叠加；大块 FP32 ReduceScatter 的对应桶 3.029 s，其中 0.340 s 不与计算叠加。这些已重叠的时间不是第一候选。

2-rank SP 组的 BF16 32 MiB AllReduce 40 次、1.569 s，与计算基本不重叠。用 `torch_to_npu` flow 找到 `_GatherBackward`。其 HCCL fallback 先全量归约 K/V 梯度，再切回 rank 所属的序列分片。

固定等形的 Qwen4 K/V gather 是一个可归因候选。前向直接批量 gather，去掉 shape metadata 小消息和 `.tolist()` 设备读回；反向对序列轴做 SUM ReduceScatter。不同长度的 shard 保留原路径。参考 trace 有 80 个四元素 metadata gather；_Gather Host 事件与 Free 的并集交集约 53 ms，不能把它当主要 Free 根因。实机先核对前向和反向，再做无 profiler 端到端对照与带 profiler 的诊断验证。

另有两次约 314 ms 的 FP32 标量 AllReduce，Host 父事件为 `ReduceLoss`。它负责 SP loss 按有效 token 加权和归约。先看两个 SP peer 上的 loss 计算、实际有效 token 分布和 collective 到达时间，再决定能否把同步移出关键路径。单 rank 不能据此断定 HCCL 带宽或 loss 数值策略有问题。

固定等形 K/V 复采证实消除了原 40 次 AllReduce 和 80 次四元素 metadata AllGather。40 次替代 ReduceScatter 仍暴露 1.591 s，对照原暴露 1.569 s。单 rank Free 降至 1.607 s，但全 32 卡无 profiler 的后 10 步只由 25.178 s 降至 25.105 s，吞吐 +0.29%。这一结果只用于归因，候选可进入同形状训练的组合实验。通信字节和 Free 的变化与整网吞吐分别记录。

关闭 SP 后未出现 2-rank SP AllReduce；32-rank 小消息 AllReduce 仍有 1 次 3 FP32 元素耗时约 94.5 ms。先查 Host 与 peer 到达。

## 持久二维 PLE 与 checkpoint

在 SP=1 的 32K trace 中，用原生 Host 事件和设备连接记录核对到，32-rank AllToAll 来自持久二维 PLE lookup（EP=1）。同一 PLE 前向和 gradient checkpoint 重算各做一次目标 rank Sort、count 交换、请求 AllToAllV、embedding 结果 AllToAllV，训练反向另做一次 embedding 梯度 AllToAllV。每 peer 1 个 INT64 的 count 交换在前向为 6.2 ms、重算为 125.7 ms。先区分重复工作及 peer 到达差，再谈 HCCL 带宽。索引请求两次各约 2.7 ms，BF16 结果两次各约 55–59 ms，梯度回传约 6.3 ms。

把请求索引、split sizes 和逆排列缓存到对应 decoder checkpoint 的一次调用，可复用整数元数据并消除重算时的 count 与请求交换。每个 layer/microbatch 单独持有，严禁跨 batch 复用；保留重算中的可微 embedding lookup、结果交换和反向梯度交换。先覆盖 2D row/column 分片、变长和重复索引、两次前向后统一 backward，再核对 NPU 端实际 collective 次数和峰值内存。SP=1 参考 shape 下缓存整数张量约 46 MiB/PLE 调用。目的 rank 有界，可用 FP32 stable Sort 并保持其逆排列，组内并列顺序相较原 unstable Sort 可能改变；用可微路径做真实梯度对照。

首次候选复采确认目标 rank 两个 AI CPU Sort 转为 MIX_AIV，525.1 → 7.1 ms。两次 count 和两次请求 AllToAllV 仍在，说明 checkpoint 路由复用未生效。镜像 FSDP2 的输入 cast 会重建 dict 和 dataclass，缓存容器必须使用普通类持有单次调用的整数路由，且按具体 checkpoint 层开启。修正后 4-rank Gloo 的 2×2 row/column mesh 对照覆盖两个同时持有计算图的 microbatch，输出逐元素一致，PLE 权重梯度在容差内。首次候选在 32×910C、SP=1、32K 固定数据的无 profiler 窗口从 16.675 → 16.152 s/step、62,884 → 64,919 物理 token/s（+3.24%）。两次窗口各处理 10,485,760 个物理和 5,202,240 个 supervised token。候选峰值 allocator 47.15/51.81 GiB，HBM 快照最大 59,378/65,536 MiB，约剩 6.01 GiB。整网对照在新 Merlin trial 上执行，记录有限的 loss/grad，未做独立重复或数值等价确认。

普通对象版在同一 Merlin trial 上完成另一个 20 步无 profiler 窗口，16.239 s/step、64,571 物理 token/s，较改动前 SP=1 吞吐 +2.68%。与仅确认发送 Sort 生效的 16.152 s/step 相差 87 ms，峰值 allocator 47.15/52.22 GiB，采样最满卡约有 5.90 GiB。用候选三组数据区分发送 Sort 的整网收益与路由复用的结构性收益。

最终同 shape 复采验证两个发送端 AI CPU Sort 消失，仅前向剩一次 MIX_AIV，3.54 ms；两次接收 Sort 保留。32-rank PLE collective 由 7 次降到 5 次，重算时的 INT64 count AllToAll 和 4,194,304 元素请求 AllToAllV 消失。结果 AllToAllV 前向、重算各一次，另一次梯度 AllToAllV。重算 BF16 结果通信从仅发送 Sort 轮的 56.9 ms 变为 92.0 ms，需跨 rank 到达时间才能归因。Level1 rank 0 step 11 中，最终 Stage 16.045 s、未重叠通信 0.694 s、Free 0.584 s；仅发送 Sort 轮分别为 16.402/0.552/1.003 s。单 rank Free 和通信曝光会随 peer 到达时机变化，方案默认值按无 profiler 全 rank 步速、显存和重复验证决定。这两项仅作性能候选，发送排序改变同键顺序，必须补梯度和整网精度对照后才可保留。

## 暴露减少时的反向 RS 检查

32 × 910C、SP1、32K 合成短程，训练第 22 步，rank 0。按 Host 上的 FSDP post_backward_reduce 筛出语言模型 40 层，排除视觉与根模块。下表为逐事件累计毫秒，不能作为整网可节省时间。

| 版本 | RS 绝对耗时 | Wait | Transit | 未掩盖 |
| --- | ---: | ---: | ---: | ---: |
| t6 | 3201.74 | 2549.06 | 652.68 | 413.33 |
| t9 | 4445.38 | 3666.25 | 779.13 | 109.42 |

t9 的未掩盖排名前两项为 AllGather、AllToAllv。累计耗时第一是 26,615,302 元素的 RS，P95 和前后段耗时差第一是 26,413,584 元素的 RS。第 39 层和第 3 层同一消息桶，耗时从 25.95 增至 178.29 ms，其中 Wait 从 11.47 增至 159.26 ms。要追查 Wait 的来源，同时单独复查第 2 层的 Transit 尖峰。不能把单次跨版本波动归因于多流改动。

在该步 68 次 RS 和 189 次 AllGather 均能关联到 AI_CPU。第 3 层 RS 的调度 kernel 在物理流 13，较通信开始早 262.40 ms。直接搜 HCCL 通信轨会漏看调度。另有一次 5 个 INT64 的 AllReduce，其 55 个通信子任务直接关联 Host launch，单列核查。上述流号和任务 ID 不适合作为其它运行的筛选条件。

在同配置另一次补采中，rank 0、1、15、16 四份单步 profile 的 68 次 RS 按消息、算法和 Host 顺序全部对齐。以各自第 39 层开始为零点，到第 3 层相对开始极差为 69.27 ms，相对完成极差为 7.50 ms。rank 0 与 15 的这次 RS 分别等待 139.98 和 66.09 ms。区间内 rank 15 比 rank 0 多用约 40.86 ms 计算、15.96 ms 未掩盖通信、12.46 ms Free。更早进入的 rank 0 多等了对端。rank 15 与 16 仍有指向未采样 rank 31 的等待，不能凭四卡样本确定全组根因或认定链路故障。复验需覆盖传播路径、同一窗口与无 profiler 步速。
