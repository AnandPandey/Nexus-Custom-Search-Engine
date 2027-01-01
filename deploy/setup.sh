#!/usr/bin/env bash
# Installs Nexus on a new Ubuntu server, or updates it:
#   bash Nexus-Custom-Search-Engine/deploy/setup.sh nexus-NAME.centralindia.cloudapp.azure.com
set -euo pipefail

site=${1:?give the address of this server, such as nexus-NAME.centralindia.cloudapp.azure.com}
cd "$(dirname "$0")/.."

# 1 GB of memory is tight while the image is built.
if ! sudo swapon --show | grep -q .; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo "/swapfile none swap sw 0 0" | sudo tee -a /etc/fstab
fi

if ! command -v docker >/dev/null; then
  sudo apt-get update
  sudo apt-get install -y docker.io docker-buildx docker-compose-v2
fi

git pull --ff-only
sudo SITE="$site" docker compose -f deploy/compose.yaml up -d --build
echo "Nexus starts at https://$site in about a minute"
