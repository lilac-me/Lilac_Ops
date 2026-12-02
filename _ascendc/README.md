# AscendC GDN

目录结构：`<chip>/gdn/{chunk_gdn_fwd,chunk_gdn_bwd}/`。
保留完整 GDN 各阶段的 `op_host`、`op_kernel`、tiling 与 CMake 依赖，包含宿主分派代码引用的多个架构分支。
上游 tests、examples 和算子文档没有重复收录；源码文件保持字节一致。

这是 [flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu) 的 GDN 源码覆盖层，
需要该仓库提供公共 CMake、`op_common`、Python 绑定等基础设施，以及兼容的 CANN / PyTorch / `torch_npu` 环境。
本目录不能独立编译。

## 使用覆盖层

在新的上游工作目录操作，避免覆盖已有开发中的改动。以下示例选择 950PR：

```bash
# 从 Lilac_Ops 仓库根目录执行。
lilac_root="$PWD"
git clone https://github.com/flashserve/flash-linear-attention-npu.git fla-npu-gdn
cd fla-npu-gdn
git checkout fc0bc08ec64e244027934046fb257ff7245d2b13
cp -R "$lilac_root/_ascendc/ascend950pr/gdn/chunk_gdn_fwd/." fla/ops/ascendc/gdn/chunk_gdn_fwd/
cp -R "$lilac_root/_ascendc/ascend950pr/gdn/chunk_gdn_bwd/." fla/ops/ascendc/gdn/chunk_gdn_bwd/
```

接着按上游该提交的安装和构建说明准备依赖并构建。
950PR 使用构建目标 `ascend950`（`--soc=ascend950` / `FLA_NPU_SOC=ascend950`）；
910B 选择 `ascend910b` 目录，使用 `ascend910b` 构建目标。
执行上游完整构建可保留前后向依赖；若使用算子过滤构建，须连同依赖阶段一起打包，不能仅复制单个 kernel 头文件。

950PR v11 相对上述上游提交的改动全部位于 GDN 子树内。
归档来源提交、上游基准提交、相对路径和 SHA-256 均保存在每个 `gdn/source_manifest.json`。
归档时只做源码一致性和静态检查，没有执行新的 CANN 编译或设备运行。

## 许可证

保留上游 [LICENSE](./LICENSE)、[NOTICE](./NOTICE) 和 [LICENSES](./LICENSES)。
代码包含 BSD 3-Clause 与 CANN Open Software License Agreement 2.0 等来源；具体文件以其文件级声明为准。
