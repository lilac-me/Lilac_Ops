# Qwen4 32K 并行对照

全局 batch 32 时，Ulysses 2 → 1 会使相同 32 卡从 16 个 DP 副本、每步 2 个 microbatch 变为 32 个 DP 副本、每步 1 个 microbatch。固定序列长度、token 数、checkpoint、EP/PLE 和 HCCL 环境。SP=1 不走固定 K/V 的跨 SP 通信。核对实际进程的 mesh、每步物理和有监督 token、首步及后 10 步的显存，并记录 loss/grad 是否有限。

EP 对照先读训练进程的真实并行 mesh。该轮 EP=1，每 rank 组装全部 256 个 expert，131,072 条路由是 32K / Ulysses 2 × top-k 8，平均 512 条/专家并不代表真实分布。两个 grouped wgrad 桶的 MAC 为 41.3% / 49.7%，Scalar 为 31.0% / 36.7%，MTE2 为 93.1% / 89.6%，流水计数可以重叠；不能只根据其中一项宣称根因。EP=4 时应核对本地 64 expert、真实路由分布、EP AllToAll 暴露、参数 mesh、PLE mesh 和整网步时。EP 变更保持其余组合固定，并与算子层改动分开做对照。

本轮 SP=1 使用相同异步 activation offload 和稳定接收 Sort，20 步结束后第 11–20 步为 16.675 s/step、62,884 物理 token/s，相对 SP=2 的 22.344 s/step 吞吐 +34.0%。两个窗口各处理 10,485,760 个物理 token 与 5,202,240 个 supervised token。rank 0 第 11 步实测单个 [1,32768] microbatch。该对照使用固定合成输入，记录有限的 loss 和 grad norm。
