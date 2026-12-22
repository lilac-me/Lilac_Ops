# 从有切分的基线持续调优

## 交给执行器之前

接入时记录实际读取的总入口绝对路径、Git 版本或文件摘要、项目适配器路径、授权的资源范围、输入与预算。先回放一次「提交 → 正在运行 → 完成 → 新候选 → 回滚」，确认能在同一命令中接续。监控进程仅轮询固定任务列表时，补齐决策和提交能力，再开始多轮长任务。轮询进程退出或会话被回收都需由可用的宿主恢复，不能承诺仅靠 Skill 在没有执行进程时持续运行。

在第一个可行配置等待训练期间，读取已完成的日志和已关闭的 profile 文件，筹备更小切分的容量估算、候选代码和局部检查。独立诊断只使用当前可核验的覆盖，标明未完成的 rank，避免把单卡结论推广到全组。拿到完整数据立即复核。数据等待可以与布局评审并行调查。先为布局和确认性对照留预算，不能把所有资源提前排给同类数据参数。

## 轮询合约

按[接入方式](adapter.md)准备可调用的项目适配器。前台运行以下命令，日志和退出码由宿主保存。

```bash
python3 scripts/run_loop.py "$work" --policy "$policy" --budget "$starts" \
  --seq-length "$SEQ_LENGTH" --adapter python3 "$project_adapter"
```

- 同步适配器直接返回最终动作结果。异步适配器提交一次，返回例如 `{"status":"queued","handle":"trial-public-id","poll_after_s":60}`。handle 仅用非敏感作业标识。间隔 1 到 600 秒。关联键为 search_id 和 id。首次提交前按关联键核查已有任务。
- run_loop 保存 pending 文件，再用同一 id、handle 和原参数发 `action=poll`，原动作在 pending_action。适配器按 handle 查询，不能在 poll 中重新提交。仍未完成时返回 queued、pending 或 running 及相同 handle。完成时直接返回原动作完整结果，例如 run、scan 和 archive_verified。OOM 用原协议，通信失败与环境故障先接回排查，不能虚构测量。落盘后调度器自动执行下一动作。用原命令和目录重启会接回未完成 handle。
- 新搜索的 measure.window 下发 steps、warmup、end、world_size。按策略中的时限和清理余量管理运行中任务。短跑与长跑步数分别来自本次需求。长跑与短跑分目录，保留原学习率计划，复测基线和最佳候选。新旧窗口不同要单独重测。等待期间的进度回复不改变调度。

## 较小切分的自动回探

新目录使用 layout_protocol=3，先执行[显存估算与自动容量探针](capacity.md)，再进入布局复审。旧目录沿用原协议，换新版策略时新建目录，关联历史证据，勿复制待提交请求。measure 如实返回 mesh.ep、sp、cp、tp、pp 以及实际派生轴，适用但关闭的轴填 1。保留模型必需的额外分片。FSDP 和复制维度不能替代 EP、SP 的评估。

1. review 请求的 simpler_meshes 列出相对当前 mesh 的变更。值是候选度数，仍须核对框架约束。对每个轴考虑较小度数及 1，并评估只保留必要轴的组合。不要因单轴中间档变慢而剪掉整个组合。大切分只是初始条件，用户明确锁定的轴才列为 locked。
2. 按容量和预计净收益排序。落实权重与状态、激活、临时工作区、预取深度、分块、卸载、重算，核对 GBS、每卡序列、梯度累积、有效 token 和样本顺序。做真实首次更新与下一步检查。不能只用周期采样余量断言能装下。用相同训练工作量测量所有候选，换布局后复核梯度归约与计算派发。
3. 在 review 返回带 target 和 batch_evidence 的 trial，或在 ready 返回按优先级排序的 probes 数组，每项包含如下字段。调度器取第一个已通过本地检查且待测的候选，下一次 review 会携带已试记录。config 是相对启动基准的完整覆盖，须保留当前有效优化。target 只写本次要调整的实际并行轴。先按单轴归因，多个轴或连同卸载变更使用 combined。以下仅示意字段，证据由项目生成。

```json
{
  "target":{"ep":4}, "config":{"ep_size":4}, "local_checks":true,
  "batch_evidence":"batch-audit.json", "memory_evidence":"peak.csv",
  "parallel_evidence":"groups.json", "reason":"验证小专家组的净收益",
  "comparison":{"kind":"single_axis","axis":"ep","derived_axes":["ep_fsdp"],
                "baseline":"control","offload":"offload.json","chunking":"chunks.json",
                "hypothesis":"比较专家交换下降与参数聚合增加"}
}
```

4. 只有确实无法试验或已有等价测量时才填写 exclusions。每项有 target、cause、reason、evidence。cause 取 locked、incompatible、capacity、measured。容量排除还须分别说明 offload、chunking、recompute、prefetch。当前能跑、暂时排队、单个热点或历史经验都不足以排除。
5. 泛化 ready 或只改 FSDP 的答复会触发 mode=simplify，适配器按相同协议回传。仍缺行动时给出 LAYOUT_BLOCKED 和 unresolved_meshes，未回答的 simplify 响应保存为 incomplete。由 Agent 修复执行器与证据后运行同一命令，仅重问未决布局，复用已测记录，不让用户选轴。预算已尽如实报告未完成。verify 用运行时 mesh 核验目标及额外变化。单次提速只做筛选，精度不通过立即回退，确认性对照通过后仍需针对新布局复扫。
