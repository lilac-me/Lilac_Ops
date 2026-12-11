# Qwen4 32K 算子调优实例

## PLE 重复展开

同一 profile 的 `aclnnRepeatInterleaveInt_RepeatInterleave_RepeatInterleave` 付出了 12 × 155–163 ms，合计 1.902 s，约 1.729 s 不与通信重叠。设备 DB 记录 INT64、262,144 → 1,048,576、AI_VECTOR_CORE、blockNum=1。用 `torch_to_npu` 核对 `aten::repeat_interleave`，结合连续三次调用与源码映射到 PLE 二维路由的 owner、shard ID、本地行号展开（因子 4）。不要误判为 attention head 广播或 MBS 增大。

这一类 Ascend C 替换按 CANNBot 简单算子路径执行。冻结 `torch.repeat_interleave(x, 4)` 的真实 NPU baseline，使用实测 shape 和 INT64 有符号测试向量逐元素比较。无端到端对照时，单算子结果只记入候选。可将固定形状实现限制在匹配的 PLE callsite，其他形状继续走通用实现。

本轮单算子实测（CANN 9.3.0、Ascend910_9382）p50：ACLNN 157.407 ms，官方 CANNBot 直调模板实现的多 block Ascend C 0.230 ms，expand + contiguous 0.262 ms，cached index_select 0.921 ms。均与原语义逐元素一致，包含有符号极值。Ascend C 与 expand 的差距约 0.032 ms/次，优先考虑无需额外共享库的 expand 路径做整网对照。本轮没有运行缺失的 ops-direct-invoke 自动化门禁，单算子实测由真机编译和独立基准提供。

PLE 局部替换的 32 卡单变量首轮实测为 23.279 s/step、45,044 物理 token/s，相对 25.178 s/step 的参考吞吐 +8.16%，工作量和峰值 reserved HBM 一致。替换限于 Qwen4 持久二维 PLE 路由的因子 4。结合 TASK_QUEUE_ENABLE=2 与固定等形 K/V 的结果应另测，不能直接叠加单项百分比。

## Sort

在稳定的接收端 Sort 上应用 FP32 keys 时，先确认 shard ID 的非负整数上界不超过 FP32 精确整数范围，验证相等 key 的顺序与输出 indices，再按真实 shape 查设备事件。32K、32 卡、SP=2 的同工作量对照中，22.961 → 22.344 s/step（吞吐 +2.76%）。rank 0 step 11 的四次接收排序切到 MIX_AIV，设备累计 6.7 ms；发送端四次 AI CPU Sort 仍为 462 ms。Stage 23.829 → 22.203 s，Free 2.325 → 1.532 s，非重叠通信 4.709 → 4.356 s。单 rank 的 Free 变化与整网步速分别记录。

发送端 SP=1 的参考为两次 AI CPU Sort 共 525.1 ms。FP32 稳定 Sort 替换后两次合计 7.1 ms。目的 rank 范围内转换可精确表示；组内相同 key 的顺序与旧 unstable sort 可能不同，需单独验证逆排列、输出和梯度。

## RoPE 与矩阵乘

本轮参考中，RoPE 前向已发射 rotary fused op，仍有前缀 slice、尾部拼回和 eager backward。具名 RoPE 设备 kernel 累计约 20.6 ms，直接终止于具名 RoPE 任务的 Free 约 14.3 ms。融合机会需把通用 slice/cat/反向子算子按 Host 父事件重新归属。

同时，参考大块 BF16 dense [16384,2048] × [8192,2048]ᵀ 的平均 Cube MAC ratio 为 92.9%，p50 约 1.70 ms；MoE 256 expert 的权重梯度 GMM [131072,2048] + [131072,1024] 为 49.7%、80 次约 263 ms。GMM 需在另一个诊断窗口取得各 expert 的真实 rows 分布和 layout 后才做小基准，不能用均匀模拟分组推断生产收益。
