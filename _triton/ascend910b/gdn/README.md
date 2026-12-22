# Ascend 910B GDN · Triton r15

归档 r15 的 GDN 入口及全部相对导入依赖，源码字节保持不变。
主要包含 forward、backward、WY 表示、Neumann solve、cumsum 与 L2 norm 相关实现。
版本及文件校验值见 [source_manifest.json](./source_manifest.json)，导入方法见 [Triton 使用说明](../../README.md)。

历史 64 例记录使用六项输出的 cosine 检查，最低约为 0.999982；另有 5 例官方测试记录。
这两项记录不能合并表述成“64 例均通过严格 FP32 逐元素验收”。本次归档没有新增设备测试或扩大正确性结论。

许可证和上游署名见 [Triton 来源说明](../../README.md#来源与许可证)。
