# Ascend 950PR GDN · AscendC v11

归档已测试的 v11 提交 `317ad866ae5bfcfff779a6258029b63ee49cbbee`。
它是优化工作分支的来源提交，不是公共上游提交；上游基准为 `fc0bc08ec64e244027934046fb257ff7245d2b13`。
该版本包含 FwdPrepare、BwdIntra、BwdFinalize 和前后向 host / tiling 的累计改动，
包括减少 V 布局转换与物化、FwdPrepare 的 L0C → L1 数据传递路径。

历史 64 例中，六项输出相对优化基线逐位一致且均有限；补充检查覆盖 72 个张量及 3 个非连续视图。
这是与既有基线的一致性结论，不等同于独立高精度参考的绝对正确性证明。
本次归档未重新执行上板测试。

文件清单和校验值见 [source_manifest.json](./source_manifest.json)。
构建和许可证说明见 [AscendC 使用说明](../../README.md)。
