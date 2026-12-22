---
name: agentloop-train-opt
description: This skill should be used when the user wants to orchestrate end-to-end Megatron or FSDP training optimization, from a real trial through capacity search, profiling, parallelism, compute, memory, communication and measured regression.
---

# AgentLoop 训练调优总入口

**先恢复用户目标和进度。** 已有实测配置时，先读[短测、精度和未达目标接续协议](references/continue-search.md)，从原始对照与最佳诊断配置继续。使用 run_loop.py 的 --continue-from 接回。分别保留整窗最快组 best 和达标组 target_candidate，各自按原请求复测，禁止跨组拼接指标。单轮复测通过后若计算占比仍未达标，继续选择新实测。用户给的数值约束优先，不能自定梯度相对偏差淘汰线。

**第一项优化是[自动估算显存和回探简单切分](references/capacity.md)。** 保留初始配置作为参照。只有用户明确锁定的轴才固定，起始大切分必须主动回探。由 Agent 自动生成项目执行器并接通 capacity_probe，按 run_loop 的目标提交短测。不能把选择并行、算显存、接入执行器或逐轮启动退回用户。

**收到端到端目标后，先落实[持续执行与更小切分搜索](references/autonomous.md)。** 在第一轮等待期间筹备布局和各域诊断。使用能接续提交的适配器驱动 run_loop，或由当前 Agent 持续处理每个动作。退出码 3、监控进度和完成一组预设实验都要自动接续。用户问进度时回复后继续原任务。不要要求用户逐轮回复“继续”。如实说明宿主能否在当前会话结束后运行。

初始大切分先留作数值和性能对照。主动回探各独立轴与可行组合，只有实际约束才能锁定起点。取数实验和 FSDP 分片实验都不能替代这项检查。

从本文件实际路径定位 AgentLoop 根目录，即 `skills/` 的父目录。先读 [优化总原则](../agentloop-optimization-principles/train.md)，保存同一份 [决策记录](../agentloop-optimization-principles/references/train-decision-record.md)。以真实训练入口、checkpoint、数据、卡型、mesh、精度及用户目标为准。

模型和框架从工作区或用户提供的 trial 获取。只需给优化目标，不要求用户提供热点或候选开关。以同工作量、可复现的历史最佳为性能参照，用户给的绝对目标另立硬条件。案例里的模型名、mesh、shape、毫秒数和旋钮不作为默认值。

完整调优先读 [闭环执行与数据契约](references/closed-loop.md)。由 Agent 按 [换模型接入协议](references/adapter.md) 驱动 [run_loop.py](scripts/run_loop.py)，完成 measure、layout、compute、propose、verify、resources，继续到验收或明确的停止条件。单次冒烟、首个算子命中和生成计划都不能作为整轮完成。

每次新训练先从任务参数或已解析的训练配置取得全局序列长度，传给 [训练适配器](references/adapter.md)。序列长度是工作量输入。固定长度任务缺值时补齐输入，不继承历史形状。多种长度分别建目录、校验显存、建立精度基准和采集。修改分片或长度后核查算子是否仍命中。

重用同一作业容器时按[环境恢复契约](references/adapter.md#重用节点时重建环境)冻结可调环境变量的默认值。按每轮请求完整重建环境，核验真实训练进程，再比较结果。缺失或继承旧值的运行单列诊断，回到原请求重测。

## 锁定工作量、目标与停止条件

先读[稳态 MFU 与计算占比](references/mfu.md)。用户仅指定新长度时，从原配置只改长度，保留 GBS。使用原配置的运行证据做容量恢复。最大化 MFU 使用 window_mfu 目标，在相同每步有效模型 FLOPs 下比较完整窗口。计算占比按用户指定阈值另行验收。通过配对但未达到目标时继续复扫和试修。禁止用完成领域遍历、内部实验次数或一项局部正收益替代目标验收。

## 从头运行和盲测

第一次扫描前不读历史案例、候选清单、既有热点结论或提示词中的建议答案。先从原生数据保存未筛选的证据和候选排序，再核对真实源码与可用开关。盲测全程隔离案例。初始配置、历史最佳、当前保留配置分别记账，回放旧证据与本轮新发现分开。历史最优单独验证能否复现。换起始配置时用 `--original` 绑定最初精度基线，不能将漂移的快版重设为正确答案。

## 阶段 0 · 先跑通真实更新，再确定显存与并行布局

先读 [显存](../agentloop-train-memory/SKILL.md) 和 [并行](../agentloop-train-parallel/SKILL.md)。固定训练语义与精度界限，检查每卡常驻量和峰值。首个控制运行兼做容量验证，覆盖权重加载、真实前反向、首次 optimizer 更新和更新后下一步。启动 OOM、更新 OOM 或 HBM 超线直接进入 layout 恢复，保留最早失败现场，不能等完整 profile。先比较最少改动的可行方案，目标是留出安全余量并缩短整步。过度卸载的搬运成本也要计入。

按 [布局搜索与对照](../agentloop-train-parallel/references/layout-search.md) 记录最少切分的可行起点、offload 和分块实测。先以单轴试验测量直接切换的代价，再按新形状评估各自调优空间。以未掩盖通信引导搜索，结合通信绝对量、计算和 Free 检查瓶颈转移，最终以无采集整步收益裁决。

用可行配置重建 A/A。计算改写前先做 layout 评审。若并行对照有价值则先单测并采集，核对实际 mesh、每卡形状、全局工作量与精度。切换布局后以前一布局的耗时预测做参考，重新分桶、关联 Host 和实测。可行布局之间用整步结果选取，不能只按最低显存选。

使用 [定量分析](../agentloop-train-profiling/SKILL.md) 核对现有 profile 或补采。冻结同实际工作量的无 profiler 基准，记录主指标、数值和资源约束。记录用户或项目给出的逐步 loss 要求、梯度检查方式与重复次数。没有明确数值上限时按接续协议逐步复核，不补造淘汰线。先验证同配置 A/A 和每步输入摘要，超界先修复控制。明确要求仅分析或核对时，基于已有证据完成该阶段及相应领域诊断。

图文任务先查数据与真实分支。纯文本 mock 只能验文本路径。按 [适配器契约](references/adapter.md) 启用 `require_real_images`，用真实样本覆盖更新后的反向、代表性图像密度和峰值。基线 OOM 时先保留失败位置与输入证据，交给 [显存技能](../agentloop-train-memory/SKILL.md) 恢复可运行基线。合成与真实场景分别报告，不能直接计算优化收益。

## 阶段 1 · 定量诊断并分派

**计算或通信只要单次达到 100 ms 就必须排查。** 按[单次 100 ms 排查规则](../agentloop-train-profiling/references/long-calls.md)独立执行 `long_call_review`。按全量原生区间发现调用，逐条给出原因、证据、可消除的工作和验证方法。每次采集先做，包括 A/A 未通过和回滚的轮次。所有命中的计算族加入必审名单。遗漏项不能用累计排名、资源已满或单卡通信已掩盖解释。

**整网优先处理计算和非 AllReduce 通信。** AllGather、ReduceScatter、AllToAll(V) 等与计算一起看，按关键路径、可消除的暴露和复现情况取舍。小整数消息也可能暴露上游瓶颈。AllReduce 记录实际类型、负载和等待，默认放到后面。调度任务只用来核对父调用和依赖。保留所有原始耗时排序，执行顺序见 `worklist` 和 `long_call_follow_up`。

**每次复采都核对上轮剩余工作。** 在进入下一个布局、优化器或组合前，逐项对照原来几次、现在几次、最慢一次多长、残余由谁产生、时间是否转移。省掉重算时单独复核首次执行。保留版变快或某个算子掉出前五，仍要追踪未解决的调用。主队列的可试项要关联具体实验或有证据的延期原因。缺证据项保留下次验证，未再触发的桶留在观察清单。旧目录、跨阶段或手工接续时，从上轮 summary 导入线索，按本次原始事件重新评审，禁止沿用旧结论。详见[长调用评审](references/adapter.md#长调用评审)。

先按 [定量分析的统一扫描](../agentloop-train-profiling/references/native-profile.md) 运行 `--scan-kernels`，无需指定热点。以 Computing、已/未重叠通信、Free、跨 shape kernel family、Host 父算子和归因覆盖率提出候选。用 [plan_round.py](scripts/plan_round.py) 生成全领域队列，逐项记录执行、延期或不适用及证据。按证据加载对应子 Skill：

| 证据或目标 | 交给 | 返回给总入口 |
| --- | --- | --- |
| 缺 profile、采样窗口、设备 shape/PMU 或统一计时口径 | [定量分析](../agentloop-train-profiling/SKILL.md) | 样本、基线、时间分解与候选定位 |
| mesh、SP/EP、分片、microbatch 或并行流水失衡 | [并行策略](../agentloop-train-parallel/SKILL.md) | 实际拓扑、工作量、跨域影响与拓扑对照 |
| 设备热点、串行反向长尾、低 MFU、GEMM/GMM 或融合 | [计算算子](../agentloop-train-compute/SKILL.md) | 原实现、形态、精度及 CANNBot/真机结果 |
| HBM、OOM、激活/optimizer swap、重计算或预取 | [显存](../agentloop-train-memory/SKILL.md) | 压力来源、各 rank 峰值、配置和容量/吞吐对照 |
| Free、Host 下发、stream/event、队列或阶段空档 | [Free 消除](../agentloop-train-free/SKILL.md) | 区间分桶、依赖归因和调度对照 |
| 通信累计耗时、长尾、逐层增长、暴露、慢 peer、冗余 collective 或多流掩盖 | [通信掩盖与去除](../agentloop-train-communication/SKILL.md) | 绝对耗时、暴露、调度路径、等待归因和复采结果 |

通信每轮独立检查两份队列。用 `communication_order` 中的索引读取 `domains.communication`。按 `kind=collective_absolute` 看累计耗时及单次 P50/P95/max，按 `kind=collective` 看未掩盖耗时，分别排序，不能只取混排前几项。完全掩盖的长尾也交通信领域处理。复采检查 `comparison.collectives.buckets` 与 `trials[].communication_review`。发生反向逐层变慢、绝对耗时增长或调度路径异常时，追到源头并试修，区分已验证的整网提速和未解决的通信问题。

使用卸载或变长输入时，按 [Host 证据与复扫](references/adapter.md#host-证据与复扫) 收集每个池的周转计数和 Host 活动。按 worklist 的 allocation_or_fill_free、optimizer_free 和 pool_turnover 追查。复采出现 check_wait_shift 时，自动联动通信、Free 与显存，分别复核慢卡、缓存和后续同步，给出可测的下一项干预。继续做同布局的计算复扫。

计算是每个就绪布局的必经动作。按 compute_order 分别核对跨形状算子族的忙时、通信外时间和反向 Host 链。自动进入 [计算算子](../agentloop-train-compute/SKILL.md) 的 CANNBot 路由，保存局部前反向、更新及真机性能证据。数据不足先主动补证，不能等用户点名算子。系统提案报告耗尽时仍要调度可执行的计算单元。

跨领域候选共享同一 baseline、rank/step 和证据路径。改变拓扑时同时核对分片、容量、通信与下发空档。明显热点直接进入对应领域诊断。

## 阶段 2 · 实验与组合

按实际关键路径选择可归因的优化单元，写收益预告、假设和回滚条件。算子事务由计算 Skill 进入现有 CANNBot 流程。系统候选按需单项验证，允许把并行、算子、显存、下发和通信等兼容改动叠加测试；单项未过固定百分比可以参与组合。用组合实测记录净收益，不累加单项百分比。

## 阶段 3 · 复采、验收与归档

用同口径重采并自动复扫，核对改动实际生效。每个计算改动单独核验命中数与回退原因。零命中回到原安全配置检查真实输入、调用参数及分支条件，修复后重试。用独立、无 profiler 的整网窗口验收工作量、主指标、数值和 HBM 等保护指标，按 [整网验收](../../docs/train-e2e-acceptance.md) 记录保留、回滚或待验证。归档完整 profiling 目录、实测证据与最终配置；单项与组合结论分别记录。把可迁移经验补到对应领域参考。


## 阶段 4 · 决定下一轮

当组合比当前对照快但没达到绝对目标时，优先查看 `queue.diagnostic` 的复扫和剩余暴露，按新增证据构造完整候选。继续用原始 A0 和已保留的 A 验收，不将筛选样本升格为基线。

运行 [training_gate.py](scripts/training_gate.py)，把状态交回 plan_round。A/A 不稳先定位首处分叉。B 精度不合格即撤销并拆分组合。筛选通过后补齐至少三组独立 A/B，验证实际生效、完整复采及资源门禁。每次保留后还需核对最初基线，重排剩余候选并继续执行。保留配置或发现更快但未达标的可用诊断配置后，从该配置的 layout 与 compute 重新开始。单项系统提速、单次复采、stop_on_gain 或计算延期都不能直接收尾。达到目标且复核完成、证据支持的候选耗尽、无法修复的阻塞或预算到界时收尾，分别报告未执行、未命中、已排除和已验证的结果。合成短程和真实收敛分别下结论。
