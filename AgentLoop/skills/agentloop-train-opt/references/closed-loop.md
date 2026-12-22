# 有界精度和整网闭环

## 在第一个候选之前

记录最初基线 A0、当前保留版 A、预算、版本、分布式环境、数据顺序、计时口径、通过条件和失败处理。用同一初始权重、optimizer/RNG/scheduler 状态、数据及 seed 冷启动两个 A。固定训练模式，记录确定性开关是否在每个进程生效。开关不保证所有算子确定。只有旧 profile 时可以排候选，不追认历史收益。

- 验证 step 从 1 连续到结束，包含预热和 profiler 前后的训练步。比较完整优化步的全局输入、有效 labels、mask/packing 边界、学习率、物理及监督 token。按逻辑样本顺序重组 SP 分片，统一 shift 时机后逐步做摘要。仅 token 总量相同不能证明可比。
- 逐步对 loss 和裁剪前 global grad norm 检查 `abs(b-a) <= atol + rtol * abs(a)`。数值、各 rank 极值均有限，检查第一处失败和偏差最大的步。零值靠绝对误差限制。不得只比较均值、末步或 finite。梯度范数不能证明方向，改变计算或归约的候选还要比较相同初态下的局部前反向、梯度张量及参数更新，整数和路由按契约检查。拓扑变化先验证 loss 分母、梯度缩放、累积和通信语义。
- 优先使用项目已有且适用于该指标的阈值，没有时按 dtype、量纲和训练目标预先规定并披露。A/A 同样受硬上限约束。超界时先分辨输入、初始化、dropout/RNG、MoE 并列排序、非确定性 atomic、归约顺序或指标统计差异。在首处分叉前保存相同状态，同批次分别重放前向、反向、更新，定位首个差异层。修复后重新做 A/A，禁止根据 B 放宽阈值或删除异常步。
- 历史 A/B 审计可用 `python3 scripts/training_gate.py old-pair.json --audit-only` 对一组 A/B 查超界。缺失指纹或重复的旧数据无权升级。真实收敛需另有代表性训练数据、足量训练长度和预先定义的评测集/下游质量界限。

## 区分三个参照

- 最初数值基线 A0 决定精度和资源界限。当前对照 A 决定每个组合相对收益。用户性能目标和同口径最佳步时共同决定最终目标，不能因为诊断用的 A 较慢就下调目标。若有多个必须超越的可比步时，将最严格的上界写进 `target_step_ms`。
- 变更布局前，优先用原始实现只切换布局。保留不变的条件，明确由布局必然引起的 DP 与梯度累积变化。精度异常时 `REPLAY_MESH_ONLY` 要求剥离附加改动，仅改变并行布局再试。`COMPARE_FIRST_UPDATE` 要求比较首个差异步之前的损失分母、梯度缩放与实际更新。改动清单来自进程记录，另查真实代码和配置差异。不得将一个新布局相对于自身的通过当成相对于 A0 的通过。
- 即使首次失败来自精度，也记录显存差、当前步时和离目标的差距。如果组合收益仍不足以击败已验证的更快布局，回到该布局的关键路径。每个布局只和同口径的控制组比，历史无精度证据的记录用于定目标，不能追认通过。

## 数值锚点和容量恢复

历史 A0 自身 HBM 已超线时，原始 gate 仍为 MEMORY_FAILED。当前 A/A 已满足 HBM、reserved、工作量和数值约束时，可进入只诊断模式。summary.release_gate 和原始 gate 文件保存发布判定，release_blocked=ORIGINAL_HBM 标明原因。当前候选还需与 A0 和当前控制分别核对。DIAGNOSTIC_ONLY 可提供下一轮 profile，不能保留或发布。A0 精度漂移、当前布局超限或证据缺失均不能据此继续升级。真实 OOM 没有完整指标时记录失败现场，不能虚构 A0。详见 [六动作协议](adapter.md)。

## 每轮调度

在本 skill 目录运行以下命令。原始 scan 来自 profiling 的统一入口。总入口负责实际发起和观察任务，脚本只做本地决策，不分配资源。

```bash
python3 scripts/plan_round.py scan.json > round.json
python3 scripts/training_gate.py manifest.json > gate.json
python3 scripts/plan_round.py scan.json --ledger gate.json > next.json
```

每轮处理全部领域的证据。对每项记录处理动作、证据文件和原因。可验证的系统改动与已有合格算子改写可组包，跳过缺证据、未通过局部验证、互斥或回退不安全的项。全新算子按计算 skill 的两种语言路径独立验证，未命中已有实现须继续分析源码，不能因查表结束就停止。组合失败先回到 A，按风险逐项撤销或二分缩小范围。组合成功只给整组归因。即使已有提速也要对新 profile 再做一次完整扫描，检查新的上限和瓶颈转移。

`plan_round.py` 接受 gate 输出，可补 `decisions`（六个领域分别给出 `state` 取 tested/deferred/inapplicable、`reason` 和 `evidence`）、`budget_exhausted`、`rescan_complete`、`remaining`。每轮保存独立文件，禁止覆盖原基线。一个控制就绪后的可执行路径如下。

1. 生成计划、做局部验证、在隔离副本运行组合 B，复采完整 profile 并验证实际 dispatch。每组结束读取门禁状态。控制不稳或缺证据只允许排障。精度或资源失败则回滚并换组合。单次达标仅用于筛选。
2. 对合格组合交错启动独立冷启动 A/B，保持配置不变。检查每对吞吐、HBM 和逐步数值。连续窗口用最慢 rank 实际完成时间除以步数，跨窗口中位数不可当作逐步 p50。如果项目要求真实逐步中位数，还要采逐步完成时间并走原 engine 的验收。
3. 保留必须通过本轮全部门禁，并回比 A0 防止多轮累积漂移。复扫后从最新保留版继续，直到目标达成、可执行候选耗尽、控制无法修复或预算到界。输出已保留/回滚/待证据清单、原始 profile、实际配置、下轮假设及终态，释放本次资源。

## manifest 格式

下面数值只示意固定短程合成对照。对正式项目使用其事先确定的门限。输入路径相对 manifest，只有通过所有门禁才返回退出码 0。其余状态返回 2，编排者须读取 JSON 继续处理。

```json
{
  "policy": {"loss":[1e-7,0.001],"grad_norm":[1e-6,0.005],"pairs":3,
    "min_gain":0.01,"reserved_delta":1073741824,"hbm_limit_mib":63488,
    "world_size":32,"steps":22,"warmup":10,"end":20},
  "controls":["a1.json","a2.json"],"candidates":[], "evidence":{}
}
```

首轮以 controls 首项为 A0，后续各轮 manifest 必须附 `original` 指向最初的 A0 文件。需要绝对目标时在 policy 设置 `target_step_ms`，所有独立候选窗口均须严格更快。没有绝对目标则按相对收益和控制噪声验收。默认要求确定性模式。若项目无法开启，事前设置 `require_determinism=false` 并保证各组模式一致，A/A、逐步容差和独立复测要求不变。每个运行文件记录唯一 `run_tag`、固定条件摘要 `identity`（权重、数据、软件、精度和固定配置）、`deterministic`、`mesh`（各并行轴或兼容字段 `mesh_sp`）、`runtime_env`（含实际候选版本和开关）。用原生布尔值 `profiling_enabled=false` 表示计时区间关闭采集。记录 `world_size, completed_steps, warmup_steps, measurement_end_step, measured_steps, max_rank_window_seconds, mean_complete_step_ms, global_physical_input_tokens_including_padding, global_supervised_tokens, max_peak_reserved_bytes, hbm_max_mib`。所有样本按步排列，例如

```json
{"samples":[{"step":1,"batch":"digest","tokens":[1048576,520224],"loss":0.004,"grad_norm":0.19,"lr":0.00001,"rank_range":[[0.004,0.004],[0.19,0.19],[0.00001,0.00001]]}]}
```

`evidence.runs` 按 controls、candidates 顺序填写所有 run_tag。核对实际记录后写入布尔值 `dispatch_verified, local_checks, profile_rescan, resources_verified`，保留相应证据路径。这些是调用方提供的核验结果，脚本无法从布尔值证明真实性。至少三对，A 的窗口极差/中位数为性能噪声，每对降时均须高于噪声且达到预设正门槛。只有 `BOUNDED_GAIN` 表示此 workload 短程达标，不能外推生产精度。

若 batch 摘要未包含分段、mask 或位置边界，固定逻辑样本顺序和规范化规则，逐步另写 `samples[].packing` 摘要，并在 policy 设 `require_packing=true`。提供该字段时所有步、所有对照和候选必须一致。缺失或漂移按工作量不匹配处理。旧记录仅在 batch 已覆盖这些语义时沿用，勿用空内容散列代替有效边界。
