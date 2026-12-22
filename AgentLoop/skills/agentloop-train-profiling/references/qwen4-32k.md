# 历史运行示例

- Qwen4 32 卡测试采 rank 0 step 11，1 个 active step。模板的训练窗口、profiler warmup/active 以真实 `step_trace_time.csv` 为准。无 profiler 对照用 20 个 step 的第 11–20 步，合成数据每个窗口有 10,485,760 个物理 token 和 5,202,240 个 supervised token。

## 跨领域复扫实例

Qwen4 35B-A3B、32×910C、32K 的初始 35.107 s/step，经 Ulysses=2 与 HCCL 零拷贝降到 25.178 s/step。固定 K/V、任务队列 2、PLE 展开组合为 22.961 s/step。后续在匹配工作量下依次测得 PLE 接收 Sort 22.344 s/step、SP=1 原 swap 16.675 s/step、PLE 发送 Sort 16.152 s/step。再复用 checkpoint 路由为 16.239 s/step，复采证实少两次 collective。单轮合成输入结果用于归因，数值等价和独立重复需另行验证。
