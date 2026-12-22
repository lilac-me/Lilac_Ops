# AgentLoop

## 训练与推理整网优化

这两条开发线各有自己的入口、初始化脚本和验收流程。按任务选择对应分支。

| 任务 | 分支 | 入口 |
| --- | --- | --- |
| Megatron、FSDP/FSDP2 训练调优 | [agentloop-train-opt-lite](https://github.com/lilac-me/Lilac_Ops/tree/agentloop-train-opt-lite/AgentLoop) | `agentloop-train-opt` |
| vLLM-Ascend 推理调优与 AISBench 回归 | [agentloop-infer-opt-v3](https://github.com/lilac-me/Lilac_Ops/tree/agentloop-infer-opt-v3/AgentLoop) | `agentloop-infer-opt` |

## 本目录的插件

以下命令适用于包含 `install.sh` 的插件目录。安装需要 Python 3、PyYAML 和所选平台的 CLI。

```bash
git clone https://github.com/lilac-me/Lilac_Ops.git
cd Lilac_Ops/AgentLoop
python3 -m pip install PyYAML

# 任选一种安装方式
bash install.sh claude-code ops
bash install.sh codex inference-model-optimize
bash install.sh dsh ops inference-model-optimize
```

Windows CMD 下使用 `install.bat codex ops` 等同名参数。省略插件名时只安装 `agentloop` 核心路由。运行 `python tools/install-unit.py status` 查看清单，安装后新开会话。

| 任务 | 按需安装的插件 | 文档和入口 |
| --- | --- | --- |
| 算子设计、实现、测试、性能剖析 | `ops` | [Triton、Ascend C、TileLang](plugins/ops/README.md) · [按热点优化](skills/ops-skills/triton/profile-driven-triton-opt/docs/model-hotspot-pass.md) |
| 部署、压测、寻优和精度排查 | `inference-model-optimize` | [推理技能](skills/inference-model-skills/SKILL.md) · [状态机](docs/ARCHITECTURE.md) |
| 批次不变性测试与 Math500 验收 | `batch-invariance-validation` | [验收流程](skills/inference-model-skills/batch-invariance-validation/batch-invariance-validation/SKILL.md) |
| GPU/PyTorch 仓库迁移到昇腾 NPU | `ecosystem-code-repository-npu-migration` | [迁移指南](plugins/ecosystem-code-repository-npu-migration/README.md) |
| VeOmni 模型适配、训练、精度与性能验证 | `veomni-agent` | [VeOmni 指南](plugins/veomni-agent/README.md) |
| 生成、更新和审查文档 | `doc-agent` | [资料工作流](plugins/doc-agent/README.md) |

### 使用示例

- 已有 Profiling 时，提供原始数据、模型启动方式和算子源码映射，请 `ops` 识别热点，分开报告单算子计时与整网回归。
- 压测已部署的 vLLM-Ascend 服务时，提供服务地址、模型、输入输出长度和并发度，请 `inference-model-optimize` 执行 `vllm-ascend-benchmark`。
- 验证批次不变性时，先确认环境和各阶段 TP 计划，再运行算子分析、功能矩阵和 Math500 验收。

## 维护与验证

[路由规则](docs/ecosystem-knowledge-graph-design.md) · [按需安装](docs/install-on-demand-design.md) · [插件注册表](catalog/README.md) · [能力评测](benchmark/README.md) · [贡献指南](CONTRIBUTING.md) · [技能模板](docs/skill-template/SKILL.md)

```bash
python3 catalog/lint_catalog.py
python3 ci/guard.py --repo .
python3 -m pytest ci -q
```

## 许可

MIT License
