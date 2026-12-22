# Triton GDN

目录结构：`<chip>/gdn/`，其中 `ascend910b` 为 r15，`ascend950pr` 为 v14。
每个目录保留入口 `chunk_gated_delta_rule_mm.py` 及其相对导入依赖。
`source_manifest.json` 记录版本、验证状态和归档源文件的 SHA-256。

## 使用

需要 Ascend NPU 环境中的 PyTorch、匹配的 `torch_npu`、CANN 与 `triton-ascend`。
这些源码不是 CPU/CUDA 后端，也没有在归档时进行新的设备编译或上板测试。
从仓库根目录运行，或将仓库根目录加入 `PYTHONPATH`：

```python
import torch_npu
from _triton.ascend910b.gdn.chunk_gated_delta_rule_mm import chunk_gated_delta_rule

# 950PR v14 改为以下导入；先阅读该目录的精度限制。
# from _triton.ascend950pr.gdn.chunk_gated_delta_rule_mm import chunk_gated_delta_rule

# q/k: [B, T, H, K], v: [B, T, H, V]
# g（log gate）/beta: [B, T, H]；所有输入均已放在目标 NPU。
o, final_state = chunk_gated_delta_rule(
    q, k, v, g, beta,
    initial_state=h0,
    output_final_state=True,
    cu_seqlens=cu_seqlens,
    chunk_size=64,
)
```

入口也提供显式 `chunk_gated_delta_rule_fwd` / `chunk_gated_delta_rule_bwd`，完整参数以源码签名为准。
不要把内部 `gdn/triton/` 目录单独加入 `PYTHONPATH`，以免遮蔽安装的 `triton` 包。
变长序列的边界、输入 dtype、维度与 stride 必须与目标场景一起验证；归档不扩大既有测试覆盖范围。

## 来源与许可证

源码来自本项目 GDN 优化分支，沿用 FLA、MindSpeed-MM 与 VeOmni 的 NPU 实现及文件级署名。
归档保留源文件字节，包括原有包说明；其中部分说明提到的上游注册器、其他算子并未随 GDN 导入依赖收录。

- FLA 的 MIT 许可证：[LICENSES/MIT.txt](./LICENSES/MIT.txt)。
- VeOmni 的 Apache 2.0 许可证：[LICENSES/Apache-2.0.txt](./LICENSES/Apache-2.0.txt)。
- FLA NPU 的混合许可证和来源说明：[FLA_NPU_LICENSE](./FLA_NPU_LICENSE)、[FLA_NPU_NOTICE](./FLA_NPU_NOTICE) 与 [LICENSES](./LICENSES)。

具体文件以其原有声明及适用的来源许可证为准。
