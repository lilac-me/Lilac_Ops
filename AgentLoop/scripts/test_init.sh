#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd -P)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for tool in claude codex trae opencode; do
  case "$tool" in
    claude) rel=.claude/skills ;;
    codex) rel=.agents/skills ;;
    trae) rel=.trae/skills ;;
    opencode) rel=.opencode/skills ;;
  esac
  for mode in train infer both; do
    target="$tmp/$tool $mode"
    mkdir "$target"
    bash "$root/init.sh" project "$tool" "$target" "$mode" >/dev/null
    if [[ "$mode" == both ]]; then
      bash "$root/init.sh" project "$tool" "$target" >/dev/null
    fi
    dest="$target/$rel"
    test -f "$dest/agentloop-optimization-principles/SKILL.md"
    test -f "$dest/profile-bottleneck-analyzer/SKILL.md"
    if [[ "$mode" == both ]]; then test -f "$dest/agentloop-opt/SKILL.md"; fi
    if [[ "$mode" == infer ]]; then test ! -e "$dest/agentloop-train-opt"
    else test -f "$dest/agentloop-train-opt/scripts/run_loop.py"; fi
    if [[ "$mode" == train ]]; then test ! -e "$dest/agentloop-infer-opt"
    else test -f "$dest/agentloop-infer-opt/SKILL.md"; fi
  done
done
dest="$tmp/conflict/.agents/skills"
mkdir -p "$dest/agentloop-infer-opt"
if bash "$root/init.sh" project codex "$tmp/conflict" >/dev/null 2>&1; then
  echo "Expected conflicting directory to be preserved" >&2
  exit 1
fi
test ! -e "$dest/agentloop-train-opt"
test ! -L "$dest/agentloop-infer-opt"
echo "AgentLoop init OK"
