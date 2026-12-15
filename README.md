# Lilac_Ops · AgentLoop 训练调优

`agentloop-train-opt-lite` 分支提供面向昇腾训练的 [AgentLoop](AgentLoop/README.md)。给出训练命令或可访问的 trial、真实工作量和资源预算，由 `agentloop-train-opt` 组织显存、并行、计算、通信和 Host 下发优化，按逐步精度与整网性能验收。

**第一次使用**　[安装到训练项目](AgentLoop/README.md#快速开始) · [配置 CANNBot](AgentLoop/docs/cannbot.md) · [复制许愿示例](AgentLoop/README.md#怎么许愿) · [实机流程](AgentLoop/docs/real-machine-test.md) · [验收标准](AgentLoop/docs/e2e-acceptance.md)

已有完整的 `ASCEND_PROFILER_OUTPUT` 时，可以先做离线诊断。上机训练另需项目环境和作业权限。生成或调优算子时再按实现路径调用 CANNBot。

## 其他算子资源

[算子生成与优化手册](cannbot_算子生成与优化_使用文档.md) · [npu-kernelbench](npu-kernelbench/) · [SFA 示例](SFA.py)
