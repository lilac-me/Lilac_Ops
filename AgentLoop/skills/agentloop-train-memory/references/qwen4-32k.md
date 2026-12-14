# Qwen4 32K 显存与 activation swap

显存同时记录全 rank 最大 torch_npu allocated/reserved 与各节点 npu-smi HBM 快照。SP=2 峰值 43.01/48.48 GiB，但驱动最高一张卡已用 57,894/65,536 MiB，快照余量约 7.46 GiB。异步 activation swap 优先检查命中的 checkpoint 层、边界张量实际 shape 和输入 dtype；本模型 SP=1 的 [1,32768,8192] BF16 边界约 0.5 GiB。只缩短尾部 offload 模块列表时，当前 VeOmni 会保留最后一个命中层，按实际驻留层数估算。通过无 profiler 步速与复采 DMA、Free 验证改动。

OOM 后先定位首次失败的步和阶段。首次 optimizer step 前优先排 activation、临时 workspace、FSDP 前向预取。确认持久 optimizer state 已分配后再判断 CPU AdamW state swap 是否能解决对应压力。用原生 profile 的 PCIe DMA 区间并集及计算覆盖量核查传输，归因到 swap 时同时核对 Host 事件和传输 stream。

SP=1 峰值 allocated/reserved 为 47.12/51.90 GiB，稳态采样最大 HBM 59,345/65,536 MiB，约剩 6.05 GiB。该余量来自 32 卡的采样快照，需与 allocator 峰值一起解读。此轮使用固定合成输入并核对有限的 loss 与 grad norm。

显式匹配层 0–35 时，日志确认匹配 36 层。最后一个命中层由 VeOmni 留在设备上，因而比匹配 40 层少卸载 4 个边界。该配置为 16.733 s/step、62,666 物理 token/s，峰值 allocated/reserved 为 47.12/52.28 GiB，HBM 采样最大 59,917/65,536 MiB，约剩 5.49 GiB。同 SP 的原 swap 为 16.675 s/step，步时仅相差 58 ms，原配置显存余量更大，因此本轮保留原 swap 方案。两种设置的有限 loss/grad 轨迹存在差异，单次 20 步实验用于性能及显存对照。

## 同为 32K 的真实图文复核

合成输入的视觉占位调用只有 4 个 patch。ShareGPT4V 首步在 32 个 rank 上合计 2097 张图片。举例来说，第 2 步一个 rank 有 67 张图片、70376 个合并前 patch，2×2 合并后有 17594 个视觉 token，已经计入 32768 的语言序列。若 27 层各持有一个 BF16、宽 1152 的完整边界，理论合计约 4.08 GiB。实际可释放量还要看复用、保存和预取。

只卸载语言层时，第 2 步视觉注意力反向申请 2.50 GiB，设备空闲 1.96 GiB。加入 27 个视觉 block 后前两步完成，第 3 步在同一类工作区再次 OOM。只验证首步或前两步都可能误判。首步和失败前的进度条不足以给出稳态步时。保留失败对照，在相同图像顺序、分辨率和并行下核对优化器状态驻留、视觉峰值、等待与工作区。预先验证启动版本和处理器依赖，启动阶段错误单独报告。
