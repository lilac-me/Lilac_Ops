---
name: agentloop-train-compute
description: This skill should be used when the user wants to profile and optimize training kernels and legal fusion candidates with CANNBot, preserving forward and backward semantics.
---

# 训练计算算子

按[单次 100 ms 排查规则](../agentloop-train-profiling/references/long-calls.md)处理 `compute_order.long_calls` 中的全部算子族。逐次检查真实派发路径，特别留意 AI CPU 实现、动态输出和排序去重。保留 ID 排序、重复键、逆索引和反向归并语义。

复用、缓存和重计算策略变更后，把已经消除的重复调用与仍须执行的首次调用分开核对。列出每类的调用次数、单次最大值、区间并集及通信外耗时，核对下游等待。命中复用计数只能说明对应路径生效。剩余长调用继续给出候选或证据缺口，即使全步已提速、该算子族排名下降。

总入口的 compute 请求由 Agent 主动完成。先核对请求引用的实际布局与 profile，再查 order.review 中每个算子族，必要时扩展到依赖的融合子图。按 [适配器协议](../agentloop-train-opt/references/adapter.md) 返回局部验证通过的单元、排除依据与阻塞项。中间不等用户确认热点。核对 kernel 的设备任务类型与 Host 调用，先分离 HCCL 调度任务。原生算子可从调用方消除冗余、改变布局或减少拷贝，生成新实现时必须进入相应的 CANNBot 事务。

1. 优先使用总入口 `--scan-kernels` 的报告，也可独立运行 [rank_device_kernels.py](scripts/rank_device_kernels.py)。先看跨 shape 的 `kernel_families`，再读 shape 分桶、Host 分组和样例关联。检查调用少却占用长时间的 AI CPU/Vector kernel。用 `sample_connection_id`、Host 链及真实 dispatch 定位源码；关联不足时进一步查 torch_to_npu / CANN API。去交叠的区间排序用于筛选候选。
   对同一前向 kernel 的完整 Host 链分组，检查是否在反向上下文重复运行。核对 checkpoint 粒度、输入可重用性与实际训练图，评估保留中间结果、异步交换或局部重算。核算额外内存、传输和同步，并要求真实反向调用及梯度不丢失。
   发现 `serial_backward` 或同一 Host 循环中的串行重分片时，按 [独立分片的反向并发](references/independent-streams.md) 核查依赖及资源余量，验证保序多流方案。纯调度试验直接复用原生算子。
2. 按 [优化总原则](../agentloop-optimization-principles/train.md) 写本轮决策。每个 CANNBot 事务选一个算子或不可拆分的融合子图，冻结实际原实现或完整原序列、真实输入、前反向 reference 和精度容差。对融合确认别名、外部消费者及训练梯度；对低利用率 GEMM/GMM 按真实 M/N/K、转置、layout、expert rows 和前后向分桶，按当前设备同 dtype 峰值算 MFU，单列 Cube MAC ratio。
3. 读 [算子语言路由](../ops-skills/triton/profile-driven-triton-opt/docs/operator-routing.md) 和按需 [整网算子接入](../ops-skills/triton/profile-driven-triton-opt/docs/model-hotspot-pass.md)。用 `model_hotspot.py prepare` 或已有 profile 定位候选。默认选择仅作建议，评审后可指定 `target_operator`，不一致时重新 prepare。已有 Triton 用 CANNBot triton-op-generator，配置已安装的真实 latency Index.md。Ascend C/CANN 原生或同语言融合走对应独立 generation request，按需用 `dispatch_operator_tasks.py`。
4. 由 CANNBot 在算子事务内自主迭代。用真实输出/梯度和真机 latency 验证，然后接回隔离整网。现有 Triton 单文件事务走 `finish`；Ascend C/融合多文件走独立集成与回归。算子收益、整网预测和整网实测分别记录。以成功执行的实际 kernel 和独立整网指标验收。

切换布局前覆盖特化命中和原生回退两条路径。对带激活重算的自定义反向，在真实 checkpoint 模式下验证回退也能完成更新。包装层与原生实现只解包一次 `ctx.saved_tensors`，可在读取前分派，或将已解包张量和所需元数据传给共用实现。单测只跑特化形状会漏掉此类错误。

复采核对每个改动的适用次数、实际命中、回退、真实形状和关键判断输入。对零命中保留原实现，追踪上游传入的长度、掩码、元数据和训练模式。存在等价信息时先证明边界和前反向一致，保留不支持输入的原路径，再重试。调用消除用符合条件且已证实跳过的次数作为命中，单靠算子名消失不足以证明成功。

5. 如果分片位置恰好覆盖完整输出且无重复写，评估分片结果拼接后一次逆置换，反向用正置换恢复。对重复、缺失或越界位置回退原语义。索引和路由改写要覆盖重复键、边界、负值与空段，验证完整置换及逆置换。转换键 dtype 时核查可精确表示范围与并列键的顺序。局部复用方案比较前向、每个可微输入的梯度和更新，复采核实预期调用确实被移除。

[历史案例](references/qwen4-32k.md)只供完成独立诊断后的非盲测复核。
