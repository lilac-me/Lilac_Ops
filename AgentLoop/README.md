# AgentLoop 训推优化

`main` 将 [训练优化](TRAIN.md) 和 [推理 V3](INFER.md) 接到同一入口。共享 Profiling 解析、算子实现语言判断和 CANNBot 派发。两端分别确定基线、验收和回滚，保留原来的单端入口。

## 本机演示

在 `Lilac_Ops/AgentLoop` 目录运行。使用 Python 3 和合成数据，无需 NPU、模型权重或 API Key。

```bash
python3 scripts/demo_joint.py
```

脚本先打印执行计划，再模拟训练候选筛选和推理 V3 的接入与回滚。输出目录由脚本打印。`runs/summary.json` 汇总两个流程的状态，`runs/train/summary.json` 记录训练搜索，`runs/infer/result.json` 记录推理任务。演示数据只用于检查流程。

## 接入项目

```bash
# 从目标项目根目录运行，路径替换为本机 checkout
bash /path/to/Lilac_Ops/AgentLoop/init.sh project codex "$PWD"
```

默认同时注册两端。最后加 `train` 或 `infer` 可单独安装。`codex` 可换为 `claude`、`trae` 或 `opencode`。初始化只在目标项目创建技能链接，遇到同名冲突会在写入前停止。新开会话后可直接输入：

> 用 agentloop-opt 分别优化当前模型的训练和 vLLM-Ascend 推理。训练保持工作量与精度，提升整步吞吐。推理固定请求集和延迟约束，提升 AISBench 输出吞吐。先给出两边的基线和预算，再分开报告单算子收益与整网收益。

| 目标 | 入口 | 优化流程 | 验收 |
| --- | --- | --- | --- |
| 训练 | [agentloop-train-opt](skills/agentloop-train-opt/SKILL.md) | 容量与并行切分 → 计算、通信、显存和 Free → 组合复测 | [整步耗时、吞吐、MFU、loss 与梯度](docs/train-e2e-acceptance.md) |
| 推理 V3 | [agentloop-infer-opt](skills/agentloop-infer-opt/SKILL.md) | 并行、Graph 与多流 → 分阶段热点 → 动态 Worker 探索 → 逐个接入 | [AISBench、精度、成功率与 SLO](docs/infer-e2e-acceptance.md) |
| 联合 | [agentloop-opt](skills/agentloop-opt/SKILL.md) | 先训练，后推理。当前作业等待外部操作时暂停 | 各自保留证据和回滚点，分别汇报 |

## 运行已准备好的实验

实机执行需要接好[训练适配器](skills/agentloop-train-opt/references/adapter.md)、[推理 V3 适配器和初始账本](docs/v3-adaptive-pool.md)，按任务准备 [CANNBot](docs/cannbot.md)。两个工作目录和目标模型副本应相互隔离。调度器不会将训练权重自动发布到推理服务。

```bash
# 单端原有参数和退出码保持不变
python3 agentloop.py train --help
python3 agentloop.py infer --help

# 先检查联合计划。将 EXP 替换为已准备好的实验目录
EXP=/path/to/experiment
python3 agentloop.py both "$EXP/runs" \
  --policy "$EXP/policy.json" --budget 8 \
  --config "$EXP/config.json" --plan "$EXP/plan.json" --ledger "$EXP/ledger" \
  --dry-run --adapter python3 "$EXP/train_adapter.py"
```

`--budget` 是训练冷启动预算，推理按自己的计划和资源配置运行。`--dry-run` 只检查策略和计划。实机运行时去掉该选项，`--adapter` 和后续参数放在最后。未提供训练适配器时，训练按原协议输出请求并以状态码 3 暂停，填好结果后在同一目录继续。训练受阻时不启动推理。已跑完搜索但无正收益时仍可执行独立的推理验收。推理已开始后，按账本恢复并为新一轮指定新的输出目录。

## 其他插件的独立安装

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
