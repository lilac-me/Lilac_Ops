# AgentLoop 训练调优

一个入口 `agentloop-train-opt`，支持 Megatron 和 FSDP/FSDP2 等训练项目。给出可复现的启动方式、工作量、目标与约束，Agent 自行找热点、设计对照、组合优化和复测。换模型或序列长度时重新建立基线。

[快速开始](#快速开始) · [怎么许愿](#怎么许愿) · [CANNBot 安装与检查](docs/cannbot.md) · [实机流程与恢复](docs/train-real-machine-test.md) · [怎样算通过](docs/train-e2e-acceptance.md)

## 一句话复测

> 用 agentloop-train-opt 从我提供的原始 trial 开始，保持训练语义、真实数据和精度约束，尽量提高整步吞吐与 MFU。请自主完成实验、验证、回退和复测，交付结果和可复用入口。

[自动容量搜索](skills/agentloop-train-opt/references/capacity.md)在首份基线后优先执行。Agent 负责准备项目执行器。先核对请求中出现 capacity_probe，能接回异步作业并继续调度。缺少执行器或实际提交权限时只能做离线分析，不能把安装成功当作端到端通过。

## 快速开始

在 **Agent 打开的训练代码仓根目录** 执行，使用 Bash、Git 和 Python 3。权重、数据和训练环境可以在远端。下面以 Codex 为例。

```bash
git clone --single-branch --branch main https://github.com/lilac-me/Lilac_Ops.git ../AgentLoop-Train
bash ../AgentLoop-Train/AgentLoop/init.sh project codex "$PWD" train
test -r .agents/skills/agentloop-train-opt/SKILL.md && echo 'AgentLoop 入口可读'
```

已有这个分支时跳过 clone。收到 ZIP 时，将其中的 `AgentLoop/` 解压到相邻的 `../AgentLoop-Train/` 下，从第二行执行。安装完成后在**训练代码仓**新开会话，确认能调用 `agentloop-train-opt`。在 Codex 中也可输入 `$agentloop-train-opt` 选择入口。

| 使用的工具 | 把命令中的 `codex` 换成 | 项目内的 Skill 目录 |
| --- | --- | --- |
| Codex | `codex` | `.agents/skills/` |
| TRAE | `trae` | `.trae/skills/` |
| Claude Code | `claude` | `.claude/skills/` |
| OpenCode | `opencode` | `.opencode/skills/` |

`init.sh` 创建 11 个项目级符号链接，含总入口、[优化总原则](skills/agentloop-optimization-principles/train.md)、六个领域、三个本地算子 Skill。保留源码目录，不要把本机绝对路径链接提交给同事。相同路径可以重复执行。遇到同名冲突会停止，先核对链接来源和版本。

### 还要装什么

在 TRAE 的训练项目目录执行 `bash ../AgentLoop-Train/AgentLoop/init.sh project trae "$PWD" train`。核对 `.trae/skills/agentloop-train-opt/SKILL.md` 指向的版本。若客户端没有发现链接，直接让 Agent 读取仓库内的总入口和相对引用。参见 [TRAE 技能使用说明](https://www.trae.ai/blog/trae_tutorial_0115) 和 [项目目录说明](https://forum.trae.cn/t/topic/2395)。

希望一次许愿持续执行时，按[自动接续和大切分回探](skills/agentloop-train-opt/references/autonomous.md)接入项目适配器。需要能提交、轮询、复核并生成下一实验的运行进程。仅有固定队列的收集器不能完成这项工作。

| 想做的事 | 还需准备 |
| --- | --- |
| 先体验分析 | 可读取的完整原生采集目录。无需申请卡或安装 CANNBot |
| 实机训练调优 | 真实启动命令或可访问的 trial、训练代码、权重、数据、训练镜像、提交和回收作业的权限、可写的结果目录 |
| 覆盖两条算子实现路径 | 按 [CANNBot 指南](docs/cannbot.md) 准备 Triton 和 Ascend C 插件，以及对应的真机编译、验证环境。可复用已有安装 |

`init.sh` 只提示本地插件线索。它不会安装 CANNBot、配置平台登录或启动训练。`install-triton.sh` 是旧算子引擎的可选依赖安装器，首次使用训练入口无需执行。平台登录使用本机或平台已有授权，勿把凭证贴进提示词或提交到代码仓。

## 怎么许愿

把尖括号换成实际值。trial 或脚本中已有的配置可以直接引用。无需提前指定热点、EP/SP 或算子实现。下面的卡数和长度仅作示例。

### 从真实任务开始

> 使用 agentloop-train-opt，从〈trial 链接或启动命令〉开始，用原始权重和真实数据。32 张 910C，全局序列长度 64K，预算〈时长或冷启动次数〉。目标是在项目原精度和显存约束内提高有效 token 吞吐。允许在预算内自动提交、复测和回收本轮任务。自行找热点，完成系统和计算优化，失败回滚。交付可复制的启动命令、配置差异、无采集步时、逐步精度对照和完整原生 profile。

要求具体步时时补充“每组候选稳态平均步时都要低于〈目标秒数〉”。图文任务注明真实图片根目录或可访问的挂载，要求核验实际解码和视觉分支。项目没有现成数值阈值时，在试候选前记录 loss、裁剪前全局梯度范数的绝对和相对容差，以及每卡 HBM 上限。

### 只看已有采集

> 使用 agentloop-train-opt，仅分析〈完整 ASCEND_PROFILER_OUTPUT 路径〉，不启动训练、不改代码。给出计算、通信总量、未掩盖通信和 Free 的时间分解，关联跨 shape 热点与 Host 父算子，按证据安排下一轮实验，列出缺少的数据。

### 换长度或遇到 OOM

> 使用 agentloop-train-opt，沿用〈训练命令〉的真实权重、数据和精度要求，分别验证 64K、128K，每个长度预算〈时长〉。先定位显存峰值，验证能完成更新并跑到下一步。各长度独立建立基准、调优和验收，列出未跑通的阶段、证据和可复现配置。

### 中断后继续

> 使用 agentloop-train-opt，接回〈上次实验目录〉及〈已有作业 ID〉。先核对远端状态和剩余预算，沿用原始精度基线与已保留配置，从未完成动作继续，避免重复提交。

## Agent 会做什么

1. [显存](skills/agentloop-train-memory/SKILL.md)与[并行](skills/agentloop-train-parallel/SKILL.md)先核对真实更新、峰值与余量。从最少切分的可行方案出发，实测 offload、分块和额外切分的代价。
2. [定量分析](skills/agentloop-train-profiling/SKILL.md)核对同配置重复基线，单独采集完整一步。按设备时间、跨形状算子族和 Host 父算子排序。
3. 每个可行布局都检查[计算](skills/agentloop-train-compute/SKILL.md)、[通信](skills/agentloop-train-communication/SKILL.md)与 [Free](skills/agentloop-train-free/SKILL.md)。同时看通信绝对耗时与暴露，系统改动后主动复扫计算。
4. [总入口](skills/agentloop-train-opt/SKILL.md)组合兼容改动、复采核实命中，按[整网验收](docs/train-e2e-acceptance.md)决定保留或回滚。区分实测、未达标、未执行和缺证据。预算不足时保留恢复位置。

变长训练与 offload 会联查 [主机缓存复用](skills/agentloop-train-memory/references/host-pool.md)、优化器尾部和通信等待。复采发现未掩盖通信下降且 Free 增长时，入口自动提示排查等待转移。适配器可按 [Host 证据协议](skills/agentloop-train-opt/references/adapter.md#host-证据与复扫) 附带分池计数。

## 更新和自检

Git 安装从训练仓执行。确认第一行输出 `main` 后再更新。ZIP 安装可在原路径替换为新版本后重新初始化。换版本前记录原提交和实验目录，运行中的实验保持原版本。

```bash
git -C ../AgentLoop-Train branch --show-current
git -C ../AgentLoop-Train pull --ff-only
bash ../AgentLoop-Train/AgentLoop/init.sh project codex "$PWD" train
git -C ../AgentLoop-Train rev-parse --short HEAD
```

可选的离线自检在 AgentLoop 源码目录执行，无需 NPU。接入其他框架见[适配器协议](skills/agentloop-train-opt/references/adapter.md)，排查单个算子见[算子引擎](docs/operator-engine.md)。

```bash
cd ../AgentLoop-Train/AgentLoop
bash scripts/test_init.sh
python3 -B -m unittest discover -s skills/agentloop-train-opt/tests
python3 -B -m unittest discover -s skills/agentloop-train-profiling/tests
```
