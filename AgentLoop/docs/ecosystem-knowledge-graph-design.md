# AgentLoop 任务路由

[ecosystem-routing](../skills/common/common/ecosystem-routing/SKILL.md) 根据仓库名与任务选择领域插件。路由只确定入口，插件自己执行工作流和验收。

```mermaid
flowchart TD
  Q[用户请求] --> R[匹配仓库别名]
  Q --> T[匹配任务触发词]
  R --> P[筛选插件]
  T --> P
  P -->|信息不足或有歧义| C[确认范围和目标]
  C --> Q
  P -->|候选明确| I[检查安装情况]
  I -->|单点操作| S[具体技能]
  I -->|完整流水线| W[编排入口与工作流]
```

## 匹配顺序

1. `catalog/repos.yaml` 注册仓库和别名。`Catalog.resolve_repos` 忽略大小写、空格、连字符和下划线，优先匹配最长的名称。例如 `vllm-ascend` 只命中昇腾后端，避免同一处文字再次命中 `vllm`。
2. `catalog/task-kinds.yaml` 记录任务触发词及相关插件、技能。一个请求可能同时命中部署、诊断和性能优化。
3. `catalog/plugins.yaml` 记录各插件关联的仓库、安装命令和执行方式。`Catalog.resolve_plugins` 优先选择任务和仓库都匹配的插件，其次考虑面向任意仓库的插件。
4. 请求有歧义时先确认目标。例如用户想提升推理吞吐，需分清是对现有服务跑一次压测，还是执行部署、寻优和回归的完整流程。前者可以直接交给 `vllm-ascend-benchmark`，后者按 `inference-model-optimize` 的 [流水线](../plugins/inference-model-optimize/workflows/optimize-pipeline.yaml) 执行。

## 维护

修改 [catalog](../catalog/README.md) 后，在 `AgentLoop/` 下运行 `python catalog/generator.py` 生成本地 `catalog/graph.json`。运行 `python catalog/lint_catalog.py` 校验别名、引用和 [回归用例](../catalog/intent-examples.yaml)，再运行 `python ci/guard.py --repo .` 核对清单。生成的 JSON 无需提交。
