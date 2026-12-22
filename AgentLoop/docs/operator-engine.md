# 单算子接入与排障

[训练总入口](../TRAIN.md)驱动多轮整网优化。这里的 `model_hotspot.py` 一次处理一个算子或一组不可拆分的融合。以下命令均在 AgentLoop 源码目录运行，`/path/to/...` 需换成实际路径。

## 对接训练后端

先检查 [CANNBot](cannbot.md) 安装。按[训练后端说明](../skills/ops-skills/triton/profile-driven-triton-opt/docs/training-backend.md)复制 [FSDP](../skills/ops-skills/triton/profile-driven-triton-opt/docs/model-pass.fsdp.example.json) 或 [Megatron](../skills/ops-skills/triton/profile-driven-triton-opt/docs/model-pass.megatron.example.json) 模板，填写训练目录、启动 argv、真实 workload、`source_map` 和 `latency_index`。示例的 20 步、12–14 步采集只适用于这套模板。远端各 rank 要能访问相同代码、环境和产物目录。

保留[分阶段旧模板](../skills/ops-skills/triton/profile-driven-triton-opt/docs/model-pass.example.json)供已有接入使用。`profile_command` 和 `benchmark_command` 不与新 `training` 配置混用。详见[单次接入协议](../skills/ops-skills/triton/profile-driven-triton-opt/docs/model-hotspot-pass.md)。

```bash
python3 plugins/ops/engine/model_hotspot.py prepare --config /path/to/model-pass.json --out ./outputs
```

核对输出目录中的 `analysis/operator_routes.json`、实际调用、参考实现、输入形状和数据依赖。训练配置可用 `target_operator` 指定完整候选名。不指定时默认选择首个可自动调优的 Triton 候选，其余项留待后续。检查 `operators/op_*/request.json` 和 `prompt.txt`。

### 已有 Triton 单文件实现

使用当前 Agent 执行 prompt，或配置实际 `tune_command` argv 后运行 tune。将 RUN_DIR 替换为 prepare 输出的目录。finish 对满足契约的补丁执行接入和回归，保留 `model_report.md`、`model_report.json` 及原始记录。

```bash
python3 plugins/ops/engine/model_hotspot.py tune --run /path/to/RUN_DIR
python3 plugins/ops/engine/model_hotspot.py finish --run /path/to/RUN_DIR
```

已配置 `tune_command` 和有效的 `latency_index` 时，也可直接执行下面的单次流程，避免对同一实验重复调用 prepare。

```bash
python3 plugins/ops/engine/model_hotspot.py run --config /path/to/model-pass.json --out ./outputs
```

### 生成、融合与 Ascend C

按[算子路由](../skills/ops-skills/triton/profile-driven-triton-opt/docs/operator-routing.md)核对 `generation_requests/task_*/request.json`。若采用外部 CLI，以下为 `cannbot-cli.json` 示例。wrapper 由运行环境提供，替换为该环境实际可用的命令。执行目录为独立任务目录，确保插件可发现，原始模型源码只读。

```json
{
  "commands": {
    "triton-op-generator": ["/path/to/your-triton-agent-wrapper", "{request}", "{prompt_file}"],
    "tilelang2ascendc-ops-generator": ["/path/to/your-ascendc-agent-wrapper", "{request}", "{prompt_file}"]
  },
  "timeout_seconds": 7200
}
```

```bash
python3 plugins/ops/engine/dispatch_operator_tasks.py \
  --run /path/to/RUN_DIR --config /path/to/cannbot-cli.json --task task_000
```

占位符还可用 `{prompt}`、`{plugin}`、`{output_dir}`、`{model_root}`。每次只传一个 `--task`，必须与当前训练状态中已选定的生成任务一致。检查 `dispatch_*/command.log` 与 `dispatch.json`。`CLI_COMPLETED_UNVERIFIED` 仅说明进程正常退出。多文件 Ascend C 和图级融合要独立编译、注册前反向、验证精度与实测性能、接入模型并完成[整网验收](train-e2e-acceptance.md)，现有 Triton 单文件 finish 无法替代这些步骤。

## 兼容旧版 Triton 依赖

`bash install-triton.sh` 仅准备本地 Triton 调优依赖。`bash install-triton.sh /path/to/model codex` 额外链接三个本地算子 Skill 和六个上游调优 Skill，也支持 `claude`。它不注册训练总入口，且不包含完整双插件。已有完整安装时避免叠加同名链接。

缺少 vendor 时调用 [vendor 脚本](../scripts/vendor-triton-op-generator.sh)，可用 `CANN_BOT_ROOT`、`CANN_BOT_SKILLS`、`CANN_BOT_TAG` 选择来源。`VENDORED_TRITON.json` 记录快照，实际依赖以文件与版本检查为准。

## 开发自测

热点分析器的测试需在已安装 `pytest` 的 Python 环境中运行。训练入口的两组自检仅使用标准库。

```bash
python3 -B -m unittest discover -s plugins/ops/engine/tests -p 'test_*.py'
python3 -B -m pytest -q skills/ops-skills/triton/profile-bottleneck-analyzer/tests
# 已安装对应 vendor 时再执行
python3 -B skills/ops-skills/triton/profile-driven-triton-opt/scripts/test_restructure_contract.py
```
