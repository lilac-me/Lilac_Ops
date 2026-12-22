# 从训练任务到可复现实验

[安装与许愿](../TRAIN.md) · [CANNBot 依赖](cannbot.md) · [验收标准](train-e2e-acceptance.md) · [仅排查单个算子](operator-engine.md)

## 第一次交给 Agent

在已注册 Skill 的训练项目开新会话。先确认 Agent 可读取启动脚本或访问 trial。也可以先让它检查接入条件，不占用设备。

> 使用 agentloop-train-opt，检查〈trial 或启动脚本〉能否做真实训练调优。列出生效的模型、权重、数据、长度、全局批次、并行布局、精度约束、可用插件和缺失权限。只读检查，不提交作业。

核对后直接用[完整许愿示例](../TRAIN.md#怎么许愿)。已有明确授权和完整输入时可以跳过只读检查。平台登录、作业配额、挂载和网络由实际环境提供。执行器须能查状态、读各 rank 日志、导出产物和回收本次资源。

## 一轮怎样运行

| 阶段 | Agent 要确认的事实 |
| --- | --- |
| 固定输入 | 原始权重、优化器与随机状态、真实数据顺序、训练版本、全局批次、有效 token、精度上限、目标、预算和退出条件。图文任务验证真实解码、图像与 patch 负载 |
| 跑通更新 | 覆盖加载、前反向、首次更新及更新后下一步，记录各 rank 峰值。OOM 先保留首次失败分配、rank 与阶段，恢复容量再做基线 |
| 建立对照 | 同一配置两次独立冷启动做 A/A。最少切分起步，先用 offload、分块等测容量和额外搬运，再单轴对照 EP、SP 等。核对实际 mesh、分片形状、梯度缩放及全局工作量 |
| 采集和分派 | 每个就绪布局采集并扫描计算、通信和 Free。按 shape 归并算子族，关联 Host 父算子，分开看通信总量和未掩盖时间。自动选择有证据的领域与算子路线 |
| 组合与复测 | 从已保留配置出发，检查补丁命中和回退。复采后再次检查计算。对相容改动做组合对照，超界回滚并定位首个分叉，未达目标时继续检查剩余候选 |
| 收尾 | 核对完整原生采集、独立 A/B、原始精度、显存与资源。交付可读启动命令、可还原配置、版本、补丁、作业标识、逐步指标、结论和未完成原因 |

**全局序列长度由任务输入。** 例如 `64K` 表示 65536 个 token。先核对框架解析结果。固定长度下，单卡张量元素数还会受 microbatch 与 SP 影响。变长 packing 使用实际分段与有效 token。每个长度独立建目录、验容量、建基线和复测。历史配置只在工作量可比时作为参照。

## 采集与计时分开

在完整 optimizer 更新边界推进计数。举例，若预热 10 步已经稳定，可用第 11 到 20 步作为连续无 profiler 计时窗口，第 21 步 profiler 预热，第 22 步采集一个完整更新。编译或数据预热更长时，在开始对照前调整窗口。窗口按项目冻结。

按[原生采集协议](../skills/agentloop-train-profiling/references/native-profile.md)启用 CPU + NPU、Level1、PipeUtilization、`record_shapes=True`，保留 DB 和文本导出。需要 Host 堆栈或接 CANNBot 契约时开启 `with_stack=True`。等解析完成后按采集 rank 归档整个 `ASCEND_PROFILER_OUTPUT/`，含原始 `trace_view.json`、DB、CSV 等。导入完整目录查看，用 DB 核查设备 shape、dtype 和 PMU。仅有时间线时注明缺失项，先补采再作依赖这些字段的判断。

## 换模型、接平台或恢复

以下是 Agent 的执行接口。一般使用者提供训练入口即可。Agent 依据[适配器协议](../skills/agentloop-train-opt/references/adapter.md)和[精度协议](../skills/agentloop-train-opt/references/closed-loop.md)准备参数。在 AgentLoop 根目录运行，`policy` 指向策略对象 JSON，`work` 为本次实验目录，`starts` 为冷启动次数预算，含重复对照与失败尝试。时限任务另设截止时间、单次保守时长和回收余量。

```bash
python3 skills/agentloop-train-opt/scripts/run_loop.py "$work" \
  --policy "$policy" --budget "$starts" --seq-length "$SEQ_LENGTH"
```

- `--seq-length` 接受整数或 K 后缀，也可在策略里给整数 `sequence_length`。两处同时给值必须一致。若从历史快版开始，用 `--original "$original_run"` 绑定最初数值基线。
- 脚本负责本地决策。退出码 3 表示有待执行请求。Agent 按请求执行 measure、layout、compute、propose、verify 或 resources，将结果原子写入指定文件，再运行原命令。项目已有执行器时在末尾追加 `--adapter python3 /path/to/project_adapter.py`。脚本本身不申请设备。
- 恢复先按请求编号和作业 ID 查远端，接回已提交动作。保持实验目录、策略与预算一致。超时先核实作业状态，防止重提。变更输入和策略时另建目录。
- 退出码 2 时查看 summary 和 gate，区分未达标、证据不足和预算耗尽。退出码 0 后仍核查保留项、资源与发布结论。用[验收标准](train-e2e-acceptance.md)解释每一项结果。
