# 训练调优中的 CANNBot

[回到训练入口](../TRAIN.md) · [实机验收](train-e2e-acceptance.md) · [单算子引擎与 CLI](operator-engine.md)

AgentLoop 自带训练编排和热点分析。CANNBot 提供算子实现、调优和校验能力。仅分析原生 profile 或调试显存、并行、通信、下发时，可先用 AgentLoop。希望 Agent 自行选择两条实现路线时，提前装齐两个插件。已有可用安装先做下方检查。

| 任务 | Agent 侧依赖 | NPU 环境 |
| --- | --- | --- |
| 现有 Triton 调优、Triton 生成 | [triton-op-generator](https://gitcode.com/cann/cannbot/blob/master/plugins-official/triton-op-generator/quickstart.md)，含 verifier、latency optimizer 等 | CANN Toolkit ≥ 9.0.0、Python ≥ 3.8、PyTorch ≥ 2.0、torch_npu、triton-ascend |
| Ascend C 生成、融合或替换 | [tilelang2ascendc-ops-generator](https://gitcode.com/cann/cannbot/blob/master/plugins-community/tilelang2ascendc-ops-generator/quickstart.md)，含直写和 TileLang 转译路径 | CANN Toolkit（上游建议 ≥ 9.0.0）、编译工具链、Python ≥ 3.8、PyTorch ≥ 2.0、torch_npu。按上游指南准备 TileLang-Ascend 编译器及匹配补丁 |

## 在运行 Agent 的环境安装

先按[快速开始](../TRAIN.md#快速开始)注册训练 Skill。插件源码安装需 Bash、Git、Python 3 和 Node.js 18+。Claude 的 Triton guard hook 还依赖 jq。确保可访问 GitCode 及其子模块、知识仓。Codex 示例按 2026-12-15 的 [CANNBot 版本](https://gitcode.com/cann/cannbot/tree/3ed28649926e25b3ff425b049334026ec2a64d92) 编写。两个插件都来自 `cann/cannbot`，共享 Skill 在子模块 `vendor/cannbot-skills`。

以下命令在训练代码仓执行。上游安装器会写项目指令、工具配置和链接，Codex 插件还可能写入用户插件缓存与配置。先检查已有 `AGENTS.md`、`.codex/` 等文件。建议在独立开发副本试装，安装后检查变更。保留两个源码目录，勿将机器专用配置和知识缓存打包进训练代码。

```bash
node --version
git clone --depth 1 --recurse-submodules --shallow-submodules https://gitcode.com/cann/cannbot.git ../cannbot
CB="$(cd ../cannbot && pwd -P)"
git -C "$CB" rev-parse HEAD
git -C "$CB" submodule status vendor/cannbot-skills
```

已有源码时跳过 clone，设好 `CB`。子模块前有 `-` 时执行 `git -C "$CB" submodule update --init --depth 1 vendor/cannbot-skills`。复现实验时记录主仓与子模块两个提交。本次核对的子模块为 `34b3934e870055ec5b6869c0b46dd4d361730a9d`。

### 先装 Ascend C

上游渲染脚本路径需要 `realpath -m`。macOS 若提示 `illegal option -- m`，可用 Homebrew 安装 `coreutils`，然后在当前终端执行 `export PATH="$(brew --prefix coreutils)/libexec/gnubin:$PATH"`。先确保下面第一行能打印绝对路径，避免生成缺少项目前缀的脚本引用。

```bash
realpath -m "$PWD/.agents/skills" &&
  bash "$CB/plugins-community/tilelang2ascendc-ops-generator/init.sh" project codex "$PWD"
```

该插件遇到项目已有 `AGENTS.md` 会保留原文件。若输出提示编排协议未加载，请对照 `$CB/plugins-community/tilelang2ascendc-ops-generator/AGENTS.md`，在算子任务上下文显式载入需要的指令，或审阅后合并。保留训练项目自身规则，整网调优仍从 `agentloop-train-opt` 开始。

### 再装 Triton

常规联网安装执行下面一条命令。上游安装器可自行拉取共享 Skill。

```bash
bash "$CB/plugins-official/triton-op-generator/init.sh" project codex "$PWD"
```

要固定为刚检出的子模块时，**用下面的命令代替上一条**。它直接调用同一仓库的 Node 安装器，也可避开 macOS Bash 3.2 给 shell 包装器传 `--skills` 时的 `SKILLS_ARGS[*]: unbound variable`。

```bash
node "$CB/script/bin/cannbot.js" install triton-op-generator \
  --tool codex --target "$PWD" --source "$CB" \
  --plugin-dir "$CB/plugins-official/triton-op-generator" \
  --skills "$CB/vendor/cannbot-skills"
```

Claude Code 和 OpenCode 将工具名改为 `claude` 或 `opencode`，并使用对应的 [Skill 目录](../TRAIN.md#快速开始)。更新上游后先对照两个 `init.sh --help` 和 quickstart。版本变化时以检出版本为准。

## 检查安装

在训练项目执行以下 Codex 示例。这里只检查文件能否读取。重开会话后再确认执行算子任务的 Agent 能发现相应插件和指令，尤其是 Agent CLI 从独立任务目录启动时。

```bash
S="$PWD/.agents/skills"
for f in agentloop-train-opt/SKILL.md \
         triton-op-verifier/SKILL.md \
         triton-latency-optimizer/references/Index.md \
         tilelang2ascend-translator/SKILL.md \
         tilelang2ascend-operator-project-init/SKILL.md
do
  if test -s "$S/$f"; then echo "OK  $f"; else echo "检查插件或路径  $f"; fi
done
```

Codex 源码安装再检查 Ascend C 生成的编译脚本路径。应打印项目目录下的完整引用。若出现 `/tilelang2ascend-translator/...` 这样的根目录路径，修复 `realpath` 后重新执行 Ascend C 初始化并复查。

```bash
grep -F "$(realpath "$PWD/.agents/skills")/tilelang2ascend-translator/scripts/build_ascendc.py" \
  .codex/agents/tilelang2ascendc-kernel-generator.md
```

全局或 marketplace 安装可能位于其他目录。若训练初始化提示未发现，先在实际 Agent 环境查找插件目录。单文件 Triton 自动接回训练时，`latency_index` 要指向可读的真实 `triton-latency-optimizer/references/Index.md`，另需真实源码映射。Ascend C 和融合需要独立编译、接入及整网回归。详见[分流契约](../skills/ops-skills/triton/profile-driven-triton-opt/docs/operator-routing.md)。

### 知识库与离线环境

- Triton 默认拉取 `cannbot-knowledge`，首次检索可能需要建索引。可按上游说明将 `CANNBOT_KNOWLEDGE_ROOT` 指向已有的 `knowledge/` 目录。仅做离线注册检查可在安装命令前设置 `CANNBOT_SKIP_DEPENDENCY_REPOS=1`。
- Ascend C 用 `--knowledge-root` 指向知识仓检出根目录。`--no-knowledge` 跳过知识库，安装器仍可能尝试获取 `asc-devkit`。检查安装日志中的缺失项。
- 跳过知识库只能验证基础注册。离线执行还要预备源码、子模块、知识库和编译依赖。能看到 Skill 文件并不能证明检索、编译或 NPU 运行成功。

### 在实际训练或算子容器里检查

```bash
npu-smi info
python3 -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())'
# 按准备使用的路径分别执行
python3 -c 'import triton; print(triton.__file__)'
python3 -c 'import tilelang; print(tilelang.__file__)'
```

按目标芯片、驱动、训练镜像选择配套版本，保留原始可复现环境。导入检查之后，用代表性 shape 与 dtype 真机编译、执行、核对前反向和参数更新。记录实现命中、回退和实测耗时。缺依赖时保留原实现，报告阻塞项，继续其他可验证的领域。
