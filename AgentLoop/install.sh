#!/usr/bin/env bash
# Usage: bash install.sh [claude-code|codex|dsh|all] [core|all|<plugin> ...]
set -euo pipefail
cd "$(dirname "$0")"

platform="${1:-claude-code}"
if (( $# )); then shift; fi
case "$platform" in
    claude-code) clients=(claude) ;;
    codex|dsh) clients=("$platform") ;;
    all) clients=(claude codex dsh) ;;
    *) echo "Unknown platform: $platform" >&2; exit 1 ;;
esac
for client in "${clients[@]}"; do
    command -v "$client" >/dev/null || { echo "Missing CLI: $client" >&2; exit 1; }
done

python=python3
if ! command -v "$python" >/dev/null; then python=python; fi
installer=("$python" tools/install-unit.py)
# Validate all requested units before creating links or registering a marketplace.
selection="$("${installer[@]}" resolve "$@")"
read -r -a units <<< "$selection"
echo "AgentLoop ($platform): $selection"

if [[ "$platform" != dsh ]]; then
    # The core reads skills/common directly.
    for unit in "${units[@]:1}"; do
        "${installer[@]}" link "$unit"
    done
fi

for client in "${clients[@]}"; do
    if [[ "$client" == dsh ]]; then
        for unit in "${units[@]}"; do
            "${installer[@]}" dsh "$unit"
        done
        continue
    fi
    action=install
    if [[ "$client" == codex ]]; then action=add; fi
    "$client" plugin marketplace add "$PWD"
    for unit in "${units[@]}"; do
        "$client" plugin "$action" "$unit@agentloop"
    done
done
echo "AgentLoop installation complete. Start a new session to load the skills."
