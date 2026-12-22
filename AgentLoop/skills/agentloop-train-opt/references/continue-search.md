# 从已测配置接续优化

用户仍在追求绝对目标时，单次加速、换机复测、完成一轮领域扫描、平台回收、内部批次结束都不能宣布完成。先核对最初参考 A0、上次最佳配置 B、同一输入顺序和完整采集。计算占比按采样卡的时间总和计算。维持计算量的前提下，平均每卡还需消除的时间等于平均 Stage 减去平均 Computing 除以目标。通信暴露或 Free 单项已经超过可用预算时，两条路径都要继续追查。减少有效计算、扩大 padding 和增加重算均不能换取合格结论。

## 短测与数值

- 用户要求每轮不超过十步时，优先无采集八步，前三步预热，第 4–8 步作连续同步窗口。需复采时加一预热和一完整采集步，合计十步。保持原训练的学习率计划、真实权重、全局 batch、打包顺序和图片。未稳态时标出波动，按许可重测，不暗中改成长跑。更长的 A0 只对齐共同数值前缀，禁止沿用不同计时窗的吞吐。
- 先读用户或项目给出的 loss 约束，未给时记录相对 A0 逐步差、均值、最大绝对差和末段趋势，调度等不改变算术的改动优先逐项核对同布局控制。不能用自定百分比淘汰候选或声称已获精度许可。用户只关心梯度异常尖峰时，在 policy 中设 `grad_mode="no_spike"`。可省略 grad_norm 或用用户给出的 [atol,rtol] 作标记。非有限数始终拒绝。新上冲和 rank 极值为核查线索，执行器自动复核同一步的原始、控制及候选走势、样本、归约、更新抽样。正式验收若有新上冲，resources 必须提供 gradient_review，含同序 runs、evidence 和 no_spike。不得伪造默认通过。原有明确的绝对界限按 bounded 模式执行。
- 仅在没有提供 loss 数值上限的**诊断接续**中可设 `"loss": "review"`。执行器逐步复查相对控制和 A0 的有符号差、最大差、末段趋势、各卡极值、首步更新与配对输入。verify 需回传 loss_evidence、loss_assessment 和 loss_reviewed。缺少证据不能选为下一轮起点。保留已冻结的数字约束，包括显式零容差，禁止为已有约束超界的候选改口径。此模式只用于继续找优化空间，不授权发布。正式验收仍按原约束执行。
- 每步用各 rank 未忽略的标签独立重算监督 token，和原始样本、打包摘要及图像逐项比较。训练分母若仅在首步采样，存 step1_only_denom，后续记录缺失。按步读取时在原有同步点后记录该步的新值，标注 step，检查是否重复使用首步快照。不向计时窗口插入额外同步。
- 新搜索可设 `screen_below_target=true`。完成数值、资源、实际命中和原生复采校验后，未达占比的更快诊断配置直接进入复扫，省去未达标配置的正式三组复测。始终保留 A 与 A0。

## 从总入口接回

将 original、control、scan 写为相对于起点清单的文件路径，分别指向 A0 记录、已测 B 记录和 B 主采样卡带算子扫描的原生报告。config 为 B 完整覆盖。冻结 policy 的 world_size、sequence_length、padded_global_batch_size、window_mfu、profile_ranks、min_compute_fraction 和实际测量窗口。控制版的采集步须与候选相同。先核验旧档案与摘要。以清单模式重启同一目录，只在有授权时扩展调度批次。示例中的预算是本次启动器批次容量。

```bash
python3 scripts/run_loop.py results --policy policy.json --continue-from source.json --budget 2 --adapter python3 project.py
```

1. diagnose 下发当前配置、各卡计算占比、剩余毫秒、计算与通信排序和历次结果。先复查布局和计算形状，再按通信绝对、暴露、Free 三条证据共同选干预。缺证据返回 profile 和 collect，执行器负责采证，返回相同 profile 与 evidence，再自动回到 diagnose。采证本身不发起额外训练，需要训练时使用 measure 并计入预算。
2. 有可实测方案时返回 profile、forecast、rollback 和符合组合协议的 units。measure 按请求给出的完整配置重新初始化并返回 run、scan、archive_verified，失败返回带 phase、evidence、oom 的 failure。所有异步动作沿用 pending 和 poll。平台回收先核对终止操作者和原任务状态，保留部分日志，不能跨进程拼计时窗。技术中断后重新申请单次有限任务，原动作从头测。人工停止和资源限制不绕过。
3. verify 必须核对 after、evidence、逐单元 hits、loss_reviewed 和 no_spike。零命中先检查补丁安装与卸载包装顺序、分片后真实形状及回退分支。调度改写要保留原算术与依赖。每次实测都重扫，失败回退并拆组合，快且未达标的配置作为下一次诊断起点。准确性状态由同布局控制约束，保留 A0 逐步差异和全部审计文件。诊断模式不批准发布。
4. 返回 2 时看 summary.next_action。RESUME_DIAGNOSIS 表示当前批次结束，目标未达且有可测方向时在原目录提高预算继续。NEEDS_NEW_EVIDENCE 只用于可定位且暂无法排除的阻塞，补证后重试同一诊断。CONFIRM_PAIRED_AB 才进入独立无采集复测及正式配对验收。无 adapter 返回 3 时由当前 Agent 执行动作并接回，不能把每次推进交给用户。

### 最快组与达标组分开复核

`summary.best` 追踪整窗 MFU 最高且步时改善的诊断配置。`summary.target_candidate` 从通过数值复核、显存和命中检查，且较接续起点同时加速并提高 MFU 的实测组中，选择达到计算占比目标的最高 MFU 组。没有时为 null。该组若慢于当前最快组，仍保留原始 `NO_E2E_GAIN`，并带有独立的 tag、request、config、step_ms、mfu 和 fraction。按各自 request 查对应实测、命中与原生采集。不要拼接不同配置的吞吐与占比。

若两组不同，继续从最快组追剩余通信和 Free，同时定位达标组的慢步，优先把验证有效的改动合到同一配置。按原脚本摘要、相同计时窗和样本独立复测，分别注明复测是否采集。无采集复测只能支持计时和数值结论。占比复现需要再次独立采集。任何一组被筛出都不表示通过正式验收。
