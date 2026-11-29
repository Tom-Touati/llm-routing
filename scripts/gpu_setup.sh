#!/usr/bin/env bash
# One-time NVIDIA setup for a bare Ubuntu 24.04 GPU instance (A10G / T4) that boots with nouveau and no driver.
# Installs the server driver, swaps nouveau for nvidia WITHOUT a reboot, and wires the container toolkit into docker.
#   ssh host 'bash -s' < scripts/gpu_setup.sh
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; echo GPU_SETUP_DONE; exit 0; fi
DRV=${DRV:-nvidia-driver-580-server}
sudo apt-get update -qq
sudo apt-get install -y -qq "linux-modules-nvidia-${DRV#nvidia-driver-}-$(uname -r)" >/dev/null 2>&1 \
  || sudo apt-get install -y -qq "$DRV" >/dev/null
sudo apt-get install -y -qq "nvidia-utils-${DRV#nvidia-driver-}" >/dev/null 2>&1 || true
# blacklist nouveau for future boots, and release it now (no reboot: the GPU is not driving a console)
printf 'blacklist nouveau\noptions nouveau modeset=0\n' | sudo tee /etc/modprobe.d/blacklist-nouveau.conf >/dev/null
for d in /sys/bus/pci/drivers/nouveau/0000:*; do [ -e "$d" ] && echo "$(basename "$d")" | sudo tee /sys/bus/pci/drivers/nouveau/unbind >/dev/null || true; done
sudo modprobe -r nouveau 2>/dev/null || true
sudo modprobe nvidia
sudo modprobe nvidia_uvm 2>/dev/null || true
# container toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
sudo apt-get update -qq && sudo apt-get install -y -qq nvidia-container-toolkit >/dev/null
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
sudo usermod -aG docker ubuntu
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo GPU_SETUP_DONE
