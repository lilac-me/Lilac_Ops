# ops

Here, we will show some classical ops on Ascend for relatively high performance.

## GDN kernels

按实现方式、芯片、算子组织源码。版本通过 Git 和每个算子目录的 `source_manifest.json` 追踪。

| 实现 | 芯片 | 目录 | 归档版本 / 状态 |
| --- | --- | --- | --- |
| Triton | Ascend 910B | [`_triton/ascend910b/gdn`](./_triton/ascend910b/gdn) | r15；保留历史 cosine 验证范围 |
| Triton | Ascend 950PR | [`_triton/ascend950pr/gdn`](./_triton/ascend950pr/gdn) | v14；严格 FP32 逐元素检查的 `dg` 尚未通过 |
| AscendC | Ascend 910B | [`_ascendc/ascend910b/gdn`](./_ascendc/ascend910b/gdn) | 保留上游 `fc0bc08` 实现 |
| AscendC | Ascend 950PR | [`_ascendc/ascend950pr/gdn`](./_ascendc/ascend950pr/gdn) | v11；保留前后向 kernel、host 和 tiling |

使用说明见 [Triton](./_triton/README.md) 和 [AscendC](./_ascendc/README.md)。
950PR Triton 的 `baseline_fixed/` 是只修复 NaN 的对照基线；它和 v14 均未通过严格 `dg` 精度门槛，当前性能收益仅作参考。
各目录保留来源和许可证；归档时未改动计算逻辑。
