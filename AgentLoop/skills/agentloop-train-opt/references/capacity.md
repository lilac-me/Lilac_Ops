# 先找到小切分的实测参照

总入口自动执行。用户只给基线和优化目标即可。Agent 从基线读取真实参数，负责适配项目和提交、监控与恢复。并行度默认可调。仅将明确限制的轴及原因写入 policy.locked_axes。禁止把输入配置里的大切分当作约束。进入新工作目录前，先核对项目执行器支持 capacity_probe、poll 和其余动作。

## 第一轮

原始配置保留为精度和性能参照。开始读配置就同步筹备简单布局，先检查模型必需切分、FSDP、优化器状态及激活卸载、重算、分块和预取。保留精度与真实分支，优先估算加载、首次更新、更新后反向和代表性图文峰值。原版第一个可用测量返回后，调度器立即发出容量探针，早于第二个对照和所有取数、通信、计算候选。原版 OOM 先走 recover。

- 从 run.mesh 提供实际 ep、sp、额外分片和派生组。保持世界大小、原序列、GBS、MBS、样本顺序与学习率。按真实数据副本数计算累积，核查整除、局部形状和逻辑样本重组。模型必需额外轴默认保留。首轮搜索不自动扩张至比起点更大的 EP 或 SP。
- [capacity.py](../scripts/capacity.py) 按各阶段实际同时存活的张量估算 HBM。根据模块和分片语义，从模型配置、参数形状、激活审计和分配记录生成 run.live_sets，每个元素包含 phase、rank、hbm_mib、evidence、allocations。每块存储只记录一次，给 storage、shape、itemsize、copies 和 scale。scale 取 fixed、sp、ep、sp_ep，分别表示不变、按局部序列、按局部专家和两者乘积变化。卸载至 CPU 的记录加 device=cpu。EP 与专家 FSDP 同步变化时，按总有效分片计算常驻量，不能把整模型乘 EP 比例。注意力二次项、临时通信缓冲区、容量对齐等无法线性估算时另作实测。已有可分离的峰值分量时也可提供 capacity_model，含 sequence_live_mib、expert_live_mib、evidence。
- 以实际峰值为底，按分量的增量重算各阶段并取最大值，优先实测预测能放下的最简单布局。如果仅有采样峰值，给出各轴独立的可扩张显存上限，从最简单的合法项开始短测。没有证据时不要伪造分量。合法性由执行器按当前框架复核。预测不能作为精度、显存通过或排除证据。

## capacity_probe 的执行器合约

1. 请求含原始 config、source_mesh、target、estimate、mode、memory_options、world_size、minimum_updates、hbm_limit_mib 和工作量。执行器只负责当前档位，不能改成别的任务。先预检合法性及安全上限，必要时用有证据的 incompatible，说明 reason 和 evidence。遇到平台故障先恢复，不得归因给模型。每次实际冷启动计入预算，至少预留第二个对照和首个完整性能测试。若时间不足报告 CAPACITY_BUDGET，不得宣称已选优。
2. simple 使用已验证的显存缓解措施；oom 返回 target、phase、rank、evidence。当前档的卸载、分块、重算和预取仍有可行手段时先在 rescue 处理同一档。逐项填 memory_checks 的 offload、chunking、recompute、prefetch 及证据。证据不全返回 CAPACITY_BLOCKED。确认容量不足才进入下一档。不要重复启动完全相同的失败配置。精度或输入不一致返回 rejected 并附原因和记录，继续其他合法档位。
3. 所有结果包含 status、target 和 evidence。fit 还须有真实生效的 mesh、可复用的完整覆盖 config、updates 至少 2、ranks 为所有卡数、hbm_max_mib、batch_evidence、parallel_evidence。batch_verified、local_checks、first_update_verified 均需为 true。先核对输入、路由、归约和初次更新的梯度及参数。时间对照必须另起完整冷启动。短测不参与性能排序，也不能替换精度锚点。
4. 初次可行只说明容量和局部检查通过。自动回到原配置复测 A/A，再用该配置做第一个完整候选。复核运行时拓扑与真实分支，逐步检查原始精度和有效样本数。此后继续比较并行、计算、通信和 Free 的组合，不能停在找到可跑档。用户指定的最终长跑独立验收。

用 `python3 -B -m unittest discover -s tests -p 'test_capacity.py'` 验证调度器。此测试使用模拟数据，不替代真实训练。代码和调度器必须保持运行，Skill 文档本身不会创建持续执行的后台服务。
