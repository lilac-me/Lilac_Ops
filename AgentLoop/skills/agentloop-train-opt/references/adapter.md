# 换模型时由 Agent 完成的接入

性能目标为 MFU 或要求计算占比时，按[MFU 数据契约和剩余瓶颈复审](mfu.md)填写工作量、峰值、采样 rank 与 residual 响应。

从训练仓库、最近一次可复现实验和用户目标开始。没有模型名到“最佳配置”的映射表。先查已有 launcher、训练日志、配置、已部署补丁和框架版本。找出训练入口、数据加载与标签变换、优化步边界、模型/优化器状态、梯度统计、并行组、采集点及释放资源的入口。把固定条件和允许改动项分开。先在已有数据上做离线检查，再用一次最短前后向检查入口、优化器封装、指标和退出流程，勿用这次冒烟结果做性能验收。

## 输入序列长度

新任务把全局序列长度作为 `--seq-length "$SEQ_LENGTH"` 输入，也可由策略文件的整数 `sequence_length` 给出。命令行接受 token 数或 K 后缀，1K 等于 1024。两处同时给出必须一致。总入口将规范化的整数写入每个请求和实验目录的冻结策略。不同长度分开建目录。历史无长度记录只允许在旧策略下彼此回放。

1. 启动脚本把请求值传给框架，例如 VeOmni 的 `data.max_seq_len`。启动时核对解析结果，运行记录的 `sequence_length` 来自生效配置。按实际步数、全局批次和序列长度检查训练 token 预算。不要把输入长度、单卡长度、padding 后的物理 token 数或有效监督 token 数混用。
2. 等长分片且每个样本补齐到固定长度时，可复用 [sequence_audit.py](../scripts/sequence_audit.py)。传入长度、SP 和所有对照通用的摘要分块数。核对整除、每行形状和每步实际样本数。按逻辑样本与 SP 顺序重组预处理后的 IDs 和 labels，尾块也要计入。按真实累积次序拼接分片。非等长或交错分片需按对应 collator 的布局还原。
3. 仅当每条逻辑样本都补齐到固定长度时上报 `padded_global_batch_size`，验收逐步校验物理 token 总数等于该值乘全局长度。变长 packing 把长度当上限，核查实测长度和分段摘要。SP 切分和专家分组不能重复放大计数。
4. 从实际张量、模型配置和路由记录取得注意力块范围、卷积形状和 MoE 行数。保持算子本身的对齐、dtype 和语义约束。未支持的形状安全回退并记录，重新对照前反向精度。至少用两种大于历史输入的长度测试配置生成、摘要和验收拒绝路径。离线测试不代表目标设备能容纳该长度。

## 图文训练的工作量核验

真实图文验收设置 policy 的 `require_real_images: true`。适配器核实数据集、图像来源和解码成功后填写 `run.data_kind="real"`，每个 sample 的 `image_workload=[图像数,合并前有效patch数]` 按实际数据去重汇总。多视图、SP 或复制时避免重复计数。可从 collator 的真实 image_grid_thw 逐行计算 t×h×w，排除 padding 和 dummy_forward。纯文本步写 [0,0]。分别记录各 rank 的最大值，交给显存技能。有图时单独记录 `image_digest`，用实际送入的图像内容、网格和样本顺序计算 SHA-256（64 位小写十六进制）。按逻辑样本顺序合并各 rank 的定长摘要。可在计时外预先生成并核实样本和变换完全一致，避免在热路径上复制设备数据。验收脚本检查计时窗口首步更新后是否有真实图文，以及各次运行逐步工作量是否匹配。仅有模型名、图像占位 mask、视觉层调用或单张样图不足以证明代表性。按目标分布核对典型与高负载批次。

## 一条命令，多轮执行

端到端任务优先使用[自动接续与切分回探](autonomous.md)中的 `--adapter` 命令和异步 poll 协议。以下无适配器命令用于 Agent 逐动作接入与调试。

在 skill 目录执行。由 Agent 依据当前项目和用户目标写出 [policy](closed-loop.md)，budget 是可执行的完整训练冷启动次数，包含 A/A、失败组合和独立复测。有设备时限时，policy 还应给 `deadline_unix`（绝对截止时间，整秒）、`cold_start_seconds`（含初始化、训练、采集和导出的保守单次用时）及 `cleanup_seconds`（清理余量）。时长不足会返回 TIME_BUDGET。已提交动作仍要接回，执行器对尚未真正提交的挂起请求也要核对平台时限，禁止到期后补发。留出原始基准和必要复测的预算，再安排独立诊断。历史快版若和原始基准不一致，优先在原始基准上做同拓扑对照。

```bash
python3 scripts/run_loop.py "$work" --policy "$policy" --budget "$starts" --seq-length "$SEQ_LENGTH"
```

从历史最快配置开始、或中途换起始版本时加 `--original "$original_run"` 冻结原始精度基准。未指定时以第一次 measure 为基准。两次新控制互相稳定但偏离原始基准会返回 REFERENCE_DRIFT，恢复原始配置，逐项检查变更。若版本摘要不同，保留为排障数据，先统一适配器再测，严禁重写摘要让它通过。只有历史时间且没有可用数值记录时，先重跑原始配置建立基准。

无需为新模型预先编写插件。退出码 3 表示 **Agent 有下一步动作**。读取 stdout 的 request 文件，按 action 完成实际工作，把 JSON 原子写到 result 路径并重新运行同一命令。不要把接入、挑热点或跑命令交给用户。若项目已有自动执行器，可在末尾加 `--adapter python3 /path/to/project_adapter.py`，逐动作从 stdin 读一个 JSON，只将结果 JSON 写到 stdout。执行器自行实现与平台的交互，禁止把 profile、模型输出或远端日志内容直接拼成执行命令。

外接执行器从 stdin 读取 `search_id` 和 `id`，分别识别实验目录和本次请求。layout 请求的 `search` 是并行搜索规则。其他动作保留同名的旧目录标识供兼容，新接入统一使用 `search_id`。

请求按序号持久化。执行器按实验目录、请求 id 和平台 run id 做幂等查找，远端已启动则接回，超时先查状态。状态日志的字节截断可能破坏 UTF-8，只对附加显示文本容错。指标 JSON 和原始归档保持严格校验。将监控器异常与训练失败分开，核对进程退出码和所有 rank 的产物后才写结果。中断恢复不会重新调用已记录的动作。策略、预算、请求内容有变化时使用新目录。运行失败先保留首错和现场，修复环境或采集问题后接回原动作，不把失败训练计入样本。缺证据或超限时停止保留，退出 2。仅当前预算内有达标配置且完成复扫才可报本轮成功。无论退出码都核对最终 summary 和每次 gate，管理好本次资源。

## 六种动作

新项目执行器还要支持[自动容量探针](capacity.md)、layout 和 compute。新协议使用新实验目录。两种动作均由 Agent 或接入的执行器完成，无需用户交接。

1. **measure** 以 config 为完整候选覆盖集，空对象为起始基线。每次从固定初态冷启动，禁用上次候选残留；运行无 profiler 窗口，按 [指标契约](closed-loop.md) 返回 `{"run": ...}`。capture 为真还要独立采一个完整 step，按 profiling skill 归档并校验哈希、检查形状/PMU 并运行 `--scan-kernels`，把原生扫描对象填到 scan、核验结果填到 archive_verified。保留文件索引和哈希。若有已测历史最优，优先重建该版本。无法复现先查版本、工作量、硬件、精度和环境差异。

### 先验证容量与布局

measure 的 phase=capacity 表示 A/A。首个控制同时验证真实训练能否完整更新。先做显存估算，按加载、首次前反向、首次更新、更新后下一步及稳态记录峰值。控制已完成时照常返回 run，执行器发现 HBM 越界会保留该数值锚点并先恢复容量。任意 measure 遇到确认的 OOM 时只返回下列结构，不能伪造 run。记录实际失败分配、首次出错的 rank、阶段与证据。平台错误与 OOM 分开处理。每次启动计入预算。

```json
{"oom":{"rank":3,"phase":"optimizer","evidence":"logs/first-allocation-failure.txt"}}
```

2. **layout** 由 Agent 顺序执行 [显存](../../agentloop-train-memory/SKILL.md) 和 [并行](../../agentloop-train-parallel/SKILL.md) 的核查。mode=recover 在控制 OOM 或 HBM 超线时接收 failures，提出未失败过的完整恢复配置。保持输入、精度和全局工作量，每次换配置重新做 A/A。缺少首次可运行的 A0 时，以首个完整可测控制作数值参照，明确无法验证与 OOM 路径全程等价。已提供的 original 始终冻结。

新搜索按[更小切分接续](autonomous.md)检查 simpler_meshes，未覆盖时追加 mode=simplify。mode=review 在 A/A、安全的更快配置或已验收组合后触发。按 profile、mesh、HBM 余量、reserved、domains 和已试方案，决定先做独立布局试验还是进入计算。review 要回传相同 profile。三种模式都需 reason、memory_evidence、parallel_evidence。status 取 trial、ready 或 blocked。trial 同时给完整 config 和 local_checks=true，适用于通过语义、合法性及容量检查的布局或恢复试验。ready 用于 review 和 simplify。以下简写仅适用于没有待测小切分的情况。blocked 需记录已排查的替代方案和具体阻塞。冷启动次数不足时只整理已有证据，不能发起额外训练。

```json
{"status":"ready","profile":"control_01","memory_evidence":"peaks.csv","parallel_evidence":"mesh.json","reason":"已完成更新，当前分片满足容量和全局批次约束"}
```

### 布局对照

layout 请求的 search 给出 [布局搜索顺序和验收口径](../../agentloop-train-parallel/references/layout-search.md)。recover 的 trial 自动归类为 capacity。review 的 trial 要在返回值中增加 comparison，kind 可取 capacity、combined、retuned 或 single_axis，分别用于容量恢复、组合、分别调优或单轴对照。单轴对照只能修改 config 的一个顶层字段，并给出如下证据。若使用嵌套配置，适配器须另核对展开后的实际差异。

```json
{"comparison":{"kind":"single_axis","axis":"ep","derived_axes":["ep_fsdp"],"baseline":"simple.json","offload":"offload.csv","chunking":"chunks.csv","hypothesis":"减少专家权重聚合等待，核对新增路由代价"}}
```

axis 和 derived_axes 使用 run.mesh 的实际维度名。仅写入由框架强制联动的维度。verify 读取 queue.layout_comparison 的 mesh_before、mesh_after、changed_axes 和 override，对照 base_profile 对应的源配置检查环境、工作量、进程组、联动关系和算子派发，返回非空 layout_evidence 证据路径。单轴未变化、缺少声明的维度、有额外变化或没有证据时不得通过验证。verify.before 仍指本轮验收控制，诊断来源可能与它不同。base_profile 和 control_profile 不同时，最终多对复测的收益属于相对控制的组合收益，不能归因于最后一个并行轴。

### 计算复核和组合

3. **compute** 由 Agent 执行 [计算算子](../../agentloop-train-compute/SKILL.md)。请求给出 profile、config、profiling、families、order 和 trials。order 分别按算子族区间并集、通信外时间及最长反向 Host 分组排序。缺失并集时总耗时仅作线索。order.review 取各列前五的并集，用于保证首轮覆盖，完整排序仍可查。不要用固定算子名或百分比过滤。需要时从对应 measure 的 scan 继续扩展排查。对每个下发的 index 返回一条与原 kernel 全名匹配的记录。按实现选择 triton、ascendc、native 或 graph，无法确认时填 unknown 并补证。处理结果为 candidate、excluded 或 blocked，分别表示已通过局部检查、证据支持排除、尚缺证据。后两类都要有原因和证据，缺证时主动补采或查源码。remaining=0 时仅用已有证据评审并记录遗留项。

candidate 必须关联同一响应中唯一的单元 id，给出事前预测、局部精度和真机性能证据及回滚方案。只有 CRITICAL 或 PARTIAL 的单元可进入整网。每个算子事务按实现语言走 CANNBot。下面是单个索引的示例。

```json
{
  "profile":"control_01",
  "reviews":[{"index":0,"kernel":"example_kernel","route":"triton","status":"candidate","unit":"tile","reason":"访存分块实测有效","evidence":"test.json"}],
  "units":[{"id":"tile","path":"PARTIAL","changes":{"tile_size":64},"exposed_ms":12.4,
            "forecast":"before.md","local_checks":true,"evidence":"test.json","rollback":"恢复原分块","compatible":[]}]
}
```

4. **propose** 读取 queue 下时间分解、按暴露时间排序的 family 与 Host、分别按累计时长和暴露时长排序的 collective、间隙、mesh 及显存余量，结合原生 trace 和源码诊断。分别执行对应领域 skill。计算决策由执行器从 queue.compute_review 生成，其他五个领域仍要给出决策。先解决容量、工作量和精度阻塞，再按关键路径和可行性组织实验。查看 trials 中的 communication_review，复核新增、消失、调用数变化、绝对耗时或尾延迟增长的桶，给出修复试验或缺证原因。不要把重叠的候选时间相加。实现新算子先走计算 skill，未通过局部门禁的单元不能入组。对已有实现也要验证实际 dispatch 和语义。返回 decisions 和 units。失败原因见 trials 和此前的 gate 文件，优先分拆失败集合；有新证据再继续，穷尽时返回 decisions 和 `"exhausted": true`，写明剩余风险。
queue.layout 对应已核验的布局。所有 units 都叠加在 base_config 上，可能来自更快的诊断配置。计算单元自动参与选择，系统侧无需重复提交其 id。直接 config 是完整配置，不能混入未声明的计算变更。拓扑探索在 layout 单独提出。系统侧返回 exhausted=true 时仍会试验未执行的合格计算组合。有阻塞时 NEEDS_NEW_EVIDENCE 需要 Agent 补证或说明当前不可恢复的原因。NEEDS_COMPUTE_SCAN 表示有设备计算却没有可用算子族，按 profiling 协议重新采集。

5. **verify** 根据 before、after、queue 在同种 profile 上验变更生效。queue.comparison 按新减旧列出 Stage 分解变化、变慢项和每个 kernel 的次数、时间变化。先确认同一逻辑 rank、同一优化步和采集范围。coverage_known 为假时回查原生 DB，缺失的 family 不能作为消除证据。查真实 kernel/字节/消息数、Host 调用链、fallback、后移的同步、显存转移和新热点。记录证据和结果，返回 `{"dispatch_verified":true,"profile_rescan":true}`，有缺口时对应字段填 false。即使精度失败也要保存复扫用于归因。
对 compute_units 中每个 id，另交 compute_dispatch，核实所有目标 rank 和实际形状上走到了哪条分支。hits 是有证据的成功命中次数，去冗余可统计确认跳过的调用。核对适用总数、回退次数与原因，部分命中若不满足假设要把 dispatch_verified 置为 false。计数为零或证据缺失将触发原安全配置上的重新评审。计算单元所用 mesh 与实测不匹配时先退回 layout。

```json
{"profile_rescan":true,"dispatch_verified":true,"compute_dispatch":{"tile":{"hits":32,"evidence":"dispatch.csv"}}}
```

6. **resources** 查 requests.runs 对应的全部运行及最紧张的 rank，检查真实环境、OOM、额外保护指标、日志、校验和、独立冷启动相互对应。返回原顺序的 runs 列表及 resources_verified。通过后还要由脚本核对逐步精度、A0、性能和阈值。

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

## 长调用评审

`measure` 的原生 scan 保留 `long_calls`，新采集须使用带 [100 ms 逐次检查](../../agentloop-train-profiling/references/long-calls.md) 的脚本。复制脚本到训练容器时一并复制同目录的 `long_calls.py`。原生采样有命中时，run_loop 在该次 measure 后发送 `long_call_review`，含 profile、optimizer_step、config 和 audit。这个动作读取证据，不启动训练，不计入冷启动。缺少行动接口时由 Agent 按相同协议处理，不能自动填通过。

返回同一 profile 和 reviews。每条包含非空的 ids 列表、status、cause、evidence、opportunity、next_test。status 取 candidate、explained 或 blocked，未能确定根因时写 blocked，在 cause 中写已知事实与缺口。按实际阻塞点估计空间，不能估计时在 opportunity 写明所缺证据。相同原因可共用分析，但所有 ID 必须恰好覆盖一次。举例中的 ID 应替换为当前 audit 的实际值。

```json
{"profile":"a0","reviews":[{"ids":["communication/12/50000000"],"status":"blocked","cause":"本卡在等待，对端到达时刻未知","evidence":"原生调用 12 及通信时间分解","opportunity":"优先消除上游等待，可回收时间待多卡对齐","next_test":"按通信组和顺序对齐生产者结束时刻，复核下游等待"}]}
```

`long_call_reviews` 保存在 summary 和后续队列中。独立运行 plan_round 时可把 reviews 列表放入 ledger.long_call_reviews。已完成评审只表示分析有记录，收益与发布仍走原验收。旧请求目录保留回放兼容性，已出具的旧报告需从原生库补扫。

### 从评审到下一轮实验

新目录冻结 `long_call_protocol=2`。先按 `long_call_review.review_order` 检查，`audit.events` 仍保持时间顺序。`previous` 只用于追溯实际起点的待办。每个事件仍须独立给出当前证据。仅在有证据表明无需单独干预时用 explained。已有局部改动、部分减少或根因已知，但仍有可消除的长调用时，继续用 candidate 或 blocked。

- `queue.long_call_follow_up` 逐条列出未解决项。primary 包括计算和非 AllReduce 逻辑通信，support 表示调度证据，later 为 AllReduce 及其调度。候选按关键路径和暴露取舍。通信单元和直接配置给出实际优化对象 `op`，例如 `hcom_allGather`。AllReduce 单独排在其他可执行单元后，不混入首批试验。如果实际改动在慢生产者上，绑定生产者的调用和证据。
- compute 的 units、propose 的 units 或直接 config 提案用 `long_call_ids` 关联本轮事件。每条 primary candidate 都要由通过局部验证的实验覆盖，或在 propose 返回 `deferred_long_calls`，逐组给出 `ids`、`reason` 和 `evidence`。缺失时只补提案，不重跑测量。已尝试的候选仍有同类长调用，复采要重新说明剩余空间。没有可执行实验且还有主队列候选时返回 NEEDS_NEW_EVIDENCE，不能报 EXHAUSTED。blocked 保留缺口和 next_test，不妨碍其他独立实验。
- `summary.long_call_reviews[profile]` 保存 follow_up 和 watch，A/A 失败或预算耗尽也保留。通过 rank、算子、输入形状、dtype 或组与元素数匹配观察线索，`previous_profile` 只指示同签名曾触发。没有再次观察到的主队列桶在 `long_call_watch` 留一条历史样例。受控比较还要核对实际步号、Host、调用序、布局、输入和组成员。手工换目录时把上次记录交给适配器，重新核对新 ID。

```json
{"units":[{"id":"lookup","long_call_ids":["compute/12/111","compute/15/222"]}],"deferred_long_calls":[{"ids":["communication/18/333"],"reason":"缺慢端到达时间","evidence":"rank0/trace.json"}]}
```

示例只展示关联字段，单元仍需按原协议给出路径、改动、局部校验与证据。

## 不同框架

- Megatron 原生日志可以提供基准时间与 loss。核实 optimizer step 和 microbatch 的关系，另取真实梯度、样本标识和词元计数。不要从吞吐倒推有效 token。流水并行只在实际计算 loss 的 stage 读取，在统一口径下归约。各 rank 显存都要记录。
- FSDP/FSDP2 在切分前留下每步全局样本与监督摘要，或确认切分顺序后复原。用训练框架已有的全局指标或 scheduler 接口取得学习率，封装优化器不保证提供 param_groups。若第一步无法读取，隔离适配器故障再从原权重重启。
- 并行、量化或算子路径改变计算顺序时，增加固定输入的 logits、实际 loss 分母、梯度向量与参数更新检查。无法直接比较分片时按逻辑参数归并。局部错误和 A/A 漂移不允许用更宽的均值阈值覆盖。若时延目标和精度约束冲突，应如实报告最接近目标的合格候选或没有合格方案。

## 复扫引导与多流证据

- 若出现 `queue.diagnostic`，其 domains 和 worklist 来自快于当前对照、通过局部检查和首次资源数值筛查、复采确认生效、但绝对目标未达的最快首测。沿 rescan 找到对应 verify 请求核对差异。可继续叠加兼容单元，units 由执行器在 base_config 上合成，直接 config 必须显式带齐依赖。外层 queue 仍对应当前保留版，diagnostic 不能改写基线或替代独立复测。
- 纯调度试验给选中单元增加 `stream_kernels` 字符串列表，直接配置时与 config 同级。取本轮设备全名，不按名称子串匹配。执行器对每个声明的 family 比较保留版和复采的完整 shape、dtype、format、任务类型、block 数及调用次数，要求出现真实并发、并发区间增加且并集缩短。结果见 verify 请求的 `queue.stream_checks` 和 summary 的 trials。缺证据或失败不能通过适配器布尔值覆盖。核查 [多流实验协议](../../agentloop-train-compute/references/independent-streams.md) 后再填写 dispatch_verified。

## Host 证据与复扫

含卸载的任务，适配器应在 measure 的 scan 中附上可获取的 `host_pools`。每项对应一个实际 rank 的一个具名池及闭区间，计数为同一次启动内区间末减区间前。区间可以覆盖多步，不能把它当成单步 profile。若只有进程退出时的累计量且启动计数为零，标为从第一步起的全程数据。旧记录缺失时保留未知。示例采用占位数据。

```json
{"host_pools":[{"run_tag":"trial_a","rank":2,"pool":"activation","start_step":2,"end_step":8,"allocations":9,"reuses":17,"evictions":4,"drops":0}]}
```

- 保持跨轮池名稳定，不能按列表顺序、地址或容量匹配。入口校验运行、rank 与覆盖范围，按 rank、池名和步区间比较。可另附 max_bytes、真实 shape 直方图、在用峰值、回退计数及来源。多卡计数与单卡 DB 分开归因，缺项的 delta 为 null。队列中的 pool_turnover 只有计数，observed_ms 为排序占位。
- 原生扫描自动生成 `host_memory`。在 `domains.memory` 读取计数和同一步的 Host 区间并集。分配与填充共用的时间取 allocation_or_fill，optimizer 可与其重叠。各类 free_overlap_ms 不能相加或当成可直接消除的时间。
- 传回 run.profiled_optimizer_step 的实际优化步。verify 的 `queue.comparison` 对比验收控制，`queue.host_review` 对比本次改动直接基于的配置。使用更快的诊断配置继续时，从 `queue.diagnostic.host_review` 和 `trials[].host_review` 跟进。若 check_wait_shift 为真，核对三领域证据，在下一次 propose 的对应 decisions 中给出修复或缺证原因。没有匹配窗口时补采，不能据此判定优化成立。
- 跨轮选同一逻辑 rank、设备、原生步和实际优化步。DB 与 CSV 不一致时保留原件与拒绝原因，取各轮合格 rank 交集，按事前采样计划选代表卡。换卡后在新目录对所有轮次重放，核对请求配置与原记录一致。交集为空则补采。不要放宽窗口容差、覆盖旧请求或挑最快的卡。

### 重用节点时重建环境

记录会跨轮继承的运行时开关。将形如 `"runtime_defaults": {"HCCL_BUFFSIZE": {"key": "buf", "default": "300"}}` 的规则写入冻结策略，数值仅为示例。measure.expected_env 从原始默认值和本次 config 每次重新计算。启动器在进程组初始化前逐项设置，回到默认值也要显式写入。多节点、各 rank 都要核对，禁止用提交脚本中的值代替运行进程观测值。成功运行回传 run.runtime_env，显存失败回传 oom.runtime_env。缺项或残留环境必须重测。只记录调优相关的非敏感变量。
