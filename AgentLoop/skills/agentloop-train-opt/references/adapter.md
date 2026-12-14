# 换模型时由 Agent 完成的接入

从训练仓库、最近一次可复现实验和用户目标开始。没有模型名到“最佳配置”的映射表。先查已有 launcher、训练日志、配置、已部署补丁和框架版本。找出训练入口、数据加载与标签变换、优化步边界、模型/优化器状态、梯度统计、并行组、采集点及释放资源的入口。把固定条件和允许改动项分开。先在已有数据上做离线检查，再用一次最短前后向检查入口、优化器封装、指标和退出流程，勿用这次冒烟结果做性能验收。

## 图文训练的工作量核验

真实图文验收设置 policy 的 `require_real_images: true`。适配器核实数据集、图像来源和解码成功后填写 `run.data_kind="real"`，每个 sample 的 `image_workload=[图像数,合并前有效patch数]` 按实际数据去重汇总。多视图、SP 或复制时避免重复计数。可从 collator 的真实 image_grid_thw 逐行计算 t×h×w，排除 padding 和 dummy_forward。纯文本步写 [0,0]。分别记录各 rank 的最大值，交给显存技能。有图时单独记录 `image_digest`，用实际送入的图像内容、网格和样本顺序计算 SHA-256（64 位小写十六进制）。按逻辑样本顺序合并各 rank 的定长摘要。可在计时外预先生成并核实样本和变换完全一致，避免在热路径上复制设备数据。验收脚本检查计时窗口首步更新后是否有真实图文，以及各次运行逐步工作量是否匹配。仅有模型名、图像占位 mask、视觉层调用或单张样图不足以证明代表性。按目标分布核对典型与高负载批次。

## 一条命令，多轮执行

在 skill 目录执行。由 Agent 依据当前项目和用户目标写出 [policy](closed-loop.md)，budget 是可执行的完整训练冷启动次数，包含 A/A、失败组合和独立复测。有设备时限时，policy 还应给 `deadline_unix`（绝对截止时间，整秒）、`cold_start_seconds`（含初始化、训练、采集和导出的保守单次用时）及 `cleanup_seconds`（清理余量）。时长不足会返回 TIME_BUDGET。已提交动作仍要接回，执行器对尚未真正提交的挂起请求也要核对平台时限，禁止到期后补发。留出原始基准和必要复测的预算，再安排独立诊断。历史快版若和原始基准不一致，优先在原始基准上做同拓扑对照。

```bash
python3 scripts/run_loop.py "$work" --policy "$policy" --budget "$starts"
```

从历史最快配置开始、或中途换起始版本时加 `--original "$original_run"` 冻结原始精度基准。未指定时以第一次 measure 为基准。两次新控制互相稳定但偏离原始基准会返回 REFERENCE_DRIFT，恢复原始配置，逐项检查变更。若版本摘要不同，保留为排障数据，先统一适配器再测，严禁重写摘要让它通过。只有历史时间且没有可用数值记录时，先重跑原始配置建立基准。

无需为新模型预先编写插件。退出码 3 表示 **Agent 有下一步动作**。读取 stdout 的 request 文件，按 action 完成实际工作，把 JSON 原子写到 result 路径并重新运行同一命令。不要把接入、挑热点或跑命令交给用户。若项目已有自动执行器，可在末尾加 `--adapter python3 /path/to/project_adapter.py`，逐动作从 stdin 读一个 JSON，只将结果 JSON 写到 stdout。执行器自行实现与平台的交互，禁止把 profile、模型输出或远端日志内容直接拼成执行命令。

请求按序号持久化。执行器按实验目录、请求 id 和平台 run id 做幂等查找，远端已启动则接回，超时先查状态。状态日志的字节截断可能破坏 UTF-8，只对附加显示文本容错。指标 JSON 和原始归档保持严格校验。将监控器异常与训练失败分开，核对进程退出码和所有 rank 的产物后才写结果。中断恢复不会重新调用已记录的动作。策略、预算、请求内容有变化时使用新目录。运行失败先保留首错和现场，修复环境或采集问题后接回原动作，不把失败训练计入样本。缺证据或超限时停止保留，退出 2。仅当前预算内有达标配置且完成复扫才可报本轮成功。无论退出码都核对最终 summary 和每次 gate，管理好本次资源。

## 四种动作

1. **measure** 以 config 为完整候选覆盖集，空对象为起始基线。每次从固定初态冷启动，禁用上次候选残留；运行无 profiler 窗口，按 [指标契约](closed-loop.md) 返回 `{"run": ...}`。capture 为真还要独立采一个完整 step，按 profiling skill 归档并校验哈希、检查形状/PMU 并运行 `--scan-kernels`，把原生扫描对象填到 scan、核验结果填到 archive_verified。保留文件索引和哈希。若有已测历史最优，优先重建该版本。无法复现先查版本、工作量、硬件、精度和环境差异。
2. **propose** 读取 queue 下时间分解、按暴露时间排序的 family 与 Host、分别按累计时长和暴露时长排序的 collective、间隙、mesh 及显存余量，结合原生 trace 和源码诊断。分别执行对应领域 skill。决策覆盖全部六个领域，包括无信号的项。先解决容量、工作量和精度阻塞，再按关键路径和可行性组织实验。查看 trials 中的 communication_review，复核新增、消失、调用数变化、绝对耗时或尾延迟增长的桶，给出修复试验或缺证原因。不要把重叠的候选时间相加。实现新算子先走计算 skill，未通过局部门禁的单元不能入组。对已有实现也要验证实际 dispatch 和语义。返回 decisions 和 units。失败原因见 trials 和此前的 gate 文件，优先分拆失败集合；有新证据再继续，穷尽时返回 decisions 和 `"exhausted": true`，写明剩余风险。
3. **verify** 根据 before、after、queue 在同种 profile 上验变更生效。queue.comparison 按新减旧列出 Stage 分解变化、变慢项和每个 kernel 的次数、时间变化。先确认同一逻辑 rank、同一优化步和采集范围。coverage_known 为假时回查原生 DB，缺失的 family 不能作为消除证据。查真实 kernel/字节/消息数、Host 调用链、fallback、后移的同步、显存转移和新热点。记录证据和结果，返回 `{"dispatch_verified":true,"profile_rescan":true}`，有缺口时对应字段填 false。即使精度失败也要保存复扫用于归因。
4. **resources** 查 requests.runs 对应的全部运行及最紧张的 rank，检查真实环境、OOM、额外保护指标、日志、校验和、独立冷启动相互对应。返回原顺序的 runs 列表及 resources_verified。通过后还要由脚本核对逐步精度、A0、性能和阈值。

领域输出的每个 unit 为独立可应用单元，必须内含所需依赖和回退条件。示意结构如下，名称与数值都从当次实测填写。

```json
{
  "id":"prefetch",
  "changes":{"forward_prefetch":true},
  "compatible":["vector_fusion"],
  "local_checks":true,
  "path":"PARTIAL",
  "exposed_ms":12.4,
  "evidence":"round01/prefetch-check.json"
}
```

仅互相明确兼容且参数不冲突的改动可组合。没有统一单项百分比门槛。一个改动依赖另一个才能运行时将其视为不可分割的单元。不可拆的已验证方案也可直接给 config 和 local_checks。局部通过、计时合格、达成用户目标和生产收敛是不同结论。最终复测不达绝对目标时返回 TARGET_MISSED，保留证据并重排，不得将较慢的初始参考替换为成功标准。

## 不同框架

- Megatron 原生日志可以提供基准时间与 loss。核实 optimizer step 和 microbatch 的关系，另取真实梯度、样本标识和词元计数。不要从吞吐倒推有效 token。流水并行只在实际计算 loss 的 stage 读取，在统一口径下归约。各 rank 显存都要记录。
- FSDP/FSDP2 在切分前留下每步全局样本与监督摘要，或确认切分顺序后复原。用训练框架已有的全局指标或 scheduler 接口取得学习率，封装优化器不保证提供 param_groups。若第一步无法读取，隔离适配器故障再从原权重重启。
- 并行、量化或算子路径改变计算顺序时，增加固定输入的 logits、实际 loss 分母、梯度向量与参数更新检查。无法直接比较分片时按逻辑参数归并。局部错误和 A/A 漂移不允许用更宽的均值阈值覆盖。若时延目标和精度约束冲突，应如实报告最接近目标的合格候选或没有合格方案。

## 复扫引导与多流证据

- 若出现 `queue.diagnostic`，其 domains 和 worklist 来自快于当前对照、通过局部检查和首次资源数值筛查、复采确认生效、但绝对目标未达的最快首测。沿 rescan 找到对应 verify 请求核对差异。可继续叠加兼容单元，提案必须显式带齐所依赖的配置。外层 queue 仍对应当前保留版，diagnostic 不能改写基线或替代独立复测。
- 纯调度试验给选中单元增加 `stream_kernels` 字符串列表，直接配置时与 config 同级。取本轮设备全名，不按名称子串匹配。执行器对每个声明的 family 比较保留版和复采的完整 shape、dtype、format、任务类型、block 数及调用次数，要求出现真实并发、并发区间增加且并集缩短。结果见 verify 请求的 `queue.stream_checks` 和 summary 的 trials。缺证据或失败不能通过适配器布尔值覆盖。核查 [多流实验协议](../../agentloop-train-compute/references/independent-streams.md) 后再填写 dispatch_verified。
