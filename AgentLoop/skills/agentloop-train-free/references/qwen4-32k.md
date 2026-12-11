# Qwen4 32K Free 与任务队列

32×910C、Ulysses 2、FSDP2、HCCL 零拷贝，rank 0 step 11 的 Stage 为 25.603 s，Free 为 2.144 s。58,001 个空档中，0.1–1 ms 桶有 5,110 段、合计 1.471 s。其中下一条设备任务在 gap 内才 launch 的有 1,810 段、0.847 s，另外 3,299 段、0.623 s 的 launch 已在 gap 前。最长两段约 33.7 ms 和 23.3 ms，分别与梯度范数 Host 操作及 AdamW Host 调用相邻或重合，仅占 Free 的约 2.7%。不要据此把所有空闲归给下发或 K/V。

对仍然重复且晚下发的间隙，单独排查复制/转置/切片及编排是否造成同步，或评估任务队列级别。若实机支持 `TASK_QUEUE_ENABLE=2`，与 1 做单变量复测，核对实际进程环境、Free 分桶、完整步速和 HBM 峰值。对已经提前 launch 的间隙，先找 stream 依赖再调并发。

同一参考 step 按原生起点切窗：12–14 s 的 Free 合计 0.865 s（microbatch 切换），24–26 s 0.799 s（反向收尾和 optimizer），合计近 78%。先看阶段边界，再看算子名字。队列 2 单项 24.987 s/step，相较 25.178 s 吞吐 +0.77%，峰值 reserved HBM 不变。复采 Free 2.090 s，晚 launch 的 0.1–1 ms 桶 0.864 s。两项单变量结果用于给组合归因。

关闭 SP 后 rank 0 Free 为 0.592 s，其中约 349 ms 集中于 step 尾部 0.84 s，约 197 ms 位于前 2 s。仅发送 Sort 的单 rank 复采 Free 为 1.003 s，加入路由复用后为 0.584 s。用依赖和多 rank 证据归因，同时比较无 profiler 的整网步时。
