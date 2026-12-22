# Ascend 950PR Triton GDN · NaN 修复基线

这是原始基线的正确性修复副本，用于与 v14 对比，不是新的性能优化版本。
修复仅涉及尾块填充、无效位置清零及边界 mask；保持原有循环、launch grid、dot 结构和 autotune 配置。

```python
from _triton.ascend950pr.gdn.baseline_fixed.chunk_gated_delta_rule_mm import chunk_gated_delta_rule
```

64 例的六项输出均有限，但 `dg` 仍未通过严格 FP32 逐元素检查。
完整验收范围与限制见 [v14 说明](../README.md#当前验证状态)。
来源和文件哈希见 [source_manifest.json](./source_manifest.json)；许可证见 [Triton 来源说明](../../../README.md#来源与许可证)。
