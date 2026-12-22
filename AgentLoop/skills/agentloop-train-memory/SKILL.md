---
name: agentloop-train-memory
description: This skill should be used when the user wants to diagnose training memory peaks or OOMs and evaluate recomputation, allocator, activation swap or optimizer offload costs.
---

# 训练显存与 swap

提供[分阶段同时存活张量与容量实测](../agentloop-train-opt/references/capacity.md)。起始配置已经可跑时也要回探更小切分。

先判定训练能否在目标输入和精度下稳定更新。容量恢复优先保持原布局，必要时与并行领域共同改变分片、SP/EP、microbatch 与累积，固定全局样本及有效 token。每次失败按总入口的 [layout 协议](../agentloop-train-opt/references/adapter.md) 记录原因与新方案。重试消失且通过安全界限后，按吞吐选择驻留、预取与卸载组合。不要把节省显存本身当作整网加速。

1. 对齐同一拓扑和 workload，记录全 rank allocator allocated/reserved 峰值、驱动 HBM 最大使用量及采样范围、主机 pinned/pageable 内存。有 OOM 时记录首个 rank、训练阶段和实际失败分配。采样快照与 allocator 峰值采用各自口径。
2. 查实际驻留的参数、梯度、optimizer state、激活、通信 buffer、预取与 workspace。首个 optimizer step 以前优先看激活/临时 workspace/预取；状态分配以后再评估 optimizer state offload。区分稳态压力与第一步初始化峰值。
3. 对 activation swap 核对实际 checkpoint 层选择、边界 shape/dtype、D2H/H2D 和是否重叠。显存余量允许时，按实际每层驻留量逐步减少 swap；有压力时对照重计算、预取、activation residency 或状态 offload。按 PCIe DMA 区间并集估算传输覆盖，再结合 Host call 和 stream 归因。
   交换打开后若出现周期性 Host 分配或填充，用实际张量字节、分桶取整、在途数量和跨步复用距离估算缓存需求。分别统计激活与核心重放池的分配、复用、驱逐和丢弃次数。按节点汇总各进程上限，核实可用主存、容器限制与锁页余量，再测试调整缓存。复采对照预热后新增分配及长 Free，避免把保留的主存误报为 HBM 节省。
4. 对照同工作量的步时、最大 HBM、长稳态或代表性长度的 OOM、CPU 带宽以及精度。以用户容量或吞吐目标判定，而非只看 reserved 下降。跨拓扑变化交回 [并行技能](../agentloop-train-parallel/SKILL.md)。

5. 发现反向上下文重复执行前向时，先测保存或复用局部结果。复采核对重复次数下降、真正反向次数不变、显存峰值和等待变化。随机层要核查 RNG 恢复与重放范围。

变长输入或卸载启用时，按 [动态形状与主机缓存](references/host-pool.md) 检查精确形状键失配、容量驱逐和异步回收。先量化实际请求，再选择容量桶和节点预算。

## 更新阶段与跨步显存压力

遇到长时间分配或通信等待，按 rank 和 step 记录训练前后、优化器各参数组开始和结束时的 allocator 累计重试、allocated、reserved。用相邻计数差分离前反向和更新，计数缺失标未知。把每组回传的状态字节、最大单参数、峰值批量、查询预算和拷贝等待分别计时。将更新区间与 Free 做交集，关联物理页申请、解映射、内存查询和同步。对照有无重试的步以及最慢 rank，保留计时窗口外的峰值。

按可用显存比例搬回状态时，核实预算是否把其他流的缓存也算进来。若换入后重试、下一步重新申请物理内存或等待被放大，试测固定上限分批。下限需容纳最大的单参数全套状态，上限要为在途传输和其他流留余量。确认形状和参数组稳定，保留越界检查、事件、拷回和释放顺序。全程状态总字节、更新次数和数学语义保持一致。分批太小可能增加同步，复查每步重试、通信到达差、梯度及参数更新。

## 图文任务的峰值

序列长度只约束打包后的语言模型输入。分别量化图像数量、空间合并前 patch、合并后视觉 token、监督 token 和语言长度。按实际 dtype，用本 rank 的 patch 数 × 视觉宽度 × 每元素字节 × 同时存活的 checkpoint 边界数估算持有量，再核对 allocator 实测。预热结束才重置峰值可能遗漏启动期 OOM。分别记录加载、首步、首次 optimizer 更新后反向与稳态峰值；区分驱动采样和精确的分配失败。

视觉反向工作区不足时，先看激活卸载计划实际命中了哪些层。若仅覆盖语言层且视觉层也使用 checkpoint，沿真实执行顺序加入视觉 block 输入，核实模块匹配数、回传及卸载、重复调用、CPU 容量和吞吐。保持图片、分辨率、并行和计算语义不变。核对首步与可比更新的 loss 和梯度，原配置中途 OOM 时不可宣称全程数值等价。复核视觉分支的 AG、RS、跨 rank 到达差和数据读取开销。

[历史案例](references/qwen4-32k.md)只供完成独立诊断后的非盲测复核。
