#!/usr/bin/env bash
# Stop the llama-server started by serve_model.sh for <model_id>.
MID=$1
PIDF=~/llm_routing/runs/logs/server_$MID.pid
[ -f "$PIDF" ] || exit 0
P=$(cat "$PIDF")
if [[ "$P" == docker:* ]]; then docker rm -f "${P#docker:}" >/dev/null 2>&1 || true; else kill "$P" 2>/dev/null || true; fi
rm -f "$PIDF"
