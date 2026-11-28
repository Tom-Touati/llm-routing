#!/usr/bin/env bash
# Print a JSON profile of the current machine and save it to ~/machine_profile.json.
# Run on every (re)connect: the spot instance alternates between g4/g5 types.
set -u
TOKEN=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60" || true)
md() { curl -s -m 2 -H "X-aws-ec2-metadata-token: $TOKEN" "http://169.254.169.254/latest/meta-data/$1" 2>/dev/null || echo unknown; }
ITYPE=$(md instance-type)
IID=$(md instance-id)
LIFECYCLE=$(md instance-life-cycle)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l || echo 0)
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || echo "")
RAM_GB=$(awk '/MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo)
VCPU=$(nproc)
DISK_FREE_GB=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9')
cat > ~/machine_profile.json <<EOF
{"instance_type": "$ITYPE", "instance_id": "$IID", "lifecycle": "$LIFECYCLE",
 "gpu": "${GPU_NAME:-none}", "gpu_count": ${GPU_COUNT:-0}, "vram_mb": ${VRAM_MB:-0}, "compute_cap": "${CC}",
 "ram_gb": $RAM_GB, "vcpu": $VCPU, "disk_free_gb": ${DISK_FREE_GB:-0}, "ts": "$(date -Is)"}
EOF
cat ~/machine_profile.json
