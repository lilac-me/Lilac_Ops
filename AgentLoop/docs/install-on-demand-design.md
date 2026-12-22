# AgentLoop 按需安装

从 `Lilac_Ops/AgentLoop` 运行安装脚本。第一个参数选择平台，后面的参数选择插件。平台和插件都可分别使用 `all`。

```bash
bash install.sh claude-code                            # 仅核心路由
bash install.sh codex ops inference-model-optimize     # 核心路由和两个领域插件
bash install.sh dsh all                               # DSH 的全部技能
bash install.sh all ops                               # 三个平台的核心路由和 ops
```

Windows CMD 使用 `install.bat` 和相同参数。首次安装前准备好 Python 3、PyYAML，以及所选平台的命令行工具。

## 安装流程

1. `tools/install-unit.py resolve` 读取 [插件注册表](../catalog/plugins.yaml)。核心插件 `agentloop` 排在首位，重复的插件只安装一次。未知插件和缺失的技能会在创建链接前报错。
2. Claude Code 和 Codex 从当前目录注册 `agentloop` 市场。核心插件直接使用 `skills/common`。领域插件从 `install.skills_root` 选择本插件声明的技能，在 `plugins/<插件名>/skills/` 下建立链接。推理部署和批次不变性共用父目录，各自只安装自己的技能。
3. DSH 从 `.dsh/skills/<技能名>/SKILL.md` 发现技能。安装脚本将所选插件的技能平铺到该目录。安装后新开会话。

## 检查与排障

```bash
python tools/install-unit.py status
python tools/install-unit.py resolve all
python tools/install-unit.py link ops
python tools/install-unit.py claude ops
python tools/install-unit.py codex ops
```

`status` 展示清单中的默认安装策略。实际安装情况用 `claude plugin list`、`codex plugin list` 或项目的 `.dsh/skills/` 检查。`claude` 和 `codex` 子命令默认只显示命令，已注册市场时可加 `--run` 执行。目录移位后重新运行安装脚本，检查旧链接是否仍指向有效的技能目录。

新增插件时同步更新 `catalog/plugins.yaml`、`.claude-plugin/marketplace.json` 和相应平台的插件清单。用 `python -m pytest ci/test_plugin_install.py -q` 检查技能归属和安装选择。测试在临时目录中使用模拟 CLI。
