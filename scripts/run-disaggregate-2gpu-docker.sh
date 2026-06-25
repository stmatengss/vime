#!/usr/bin/env bash
# One-click 2-GPU train/inference disaggregation smoke test inside vllm/vime Docker.
#
# Layout (non-colocate):
#   GPU 0 -> Megatron actor training
#   GPU 1 -> vLLM rollout inference
#
# Rollout tensors are transferred via Mooncake DataProto (setup_dummy for smoke).
# Model and dataset are downloaded from ModelScope on first run.
#
# Usage:
#   bash scripts/run-disaggregate-2gpu-docker.sh
#
# Optional env overrides:
#   VIME_IMAGE=vllm/vime:latest
#   VIME_REPO=/path/to/vime          # default: repo root containing this script
#   VIME_MODELS_DIR=/root/models
#   VIME_DATASETS_DIR=/root/datasets
#   CUDA_VISIBLE_DEVICES=0,1         # host GPUs passed into the container
#   SKIP_PULL=1                      # skip docker pull
#   SKIP_MODELSCOPE_INSTALL=1        # skip pip install modelscope in container

set -euo pipefail

VIME_IMAGE="${VIME_IMAGE:-vllm/vime:latest}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
VIME_REPO="${VIME_REPO:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
VIME_MODELS_DIR="${VIME_MODELS_DIR:-/root/models}"
VIME_DATASETS_DIR="${VIME_DATASETS_DIR:-/root/datasets}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
NUM_GPUS="$(awk -F, '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")"

if [[ "${NUM_GPUS}" -ne 2 ]]; then
  echo "This smoke test expects exactly 2 GPUs; set CUDA_VISIBLE_DEVICES=0,1 (got: ${CUDA_VISIBLE_DEVICES})." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is not installed." >&2
  exit 1
fi

if [[ "${SKIP_PULL:-0}" != "1" ]]; then
  echo "==> Pulling ${VIME_IMAGE}"
  docker pull "${VIME_IMAGE}"
fi

echo "==> Checking Docker GPU access"
if ! docker run --rm --gpus all "${VIME_IMAGE}" nvidia-smi -L >/dev/null 2>&1; then
  echo "Docker cannot access GPUs. Install/configure NVIDIA Container Toolkit, then retry." >&2
  exit 1
fi

mkdir -p "${VIME_MODELS_DIR}" "${VIME_DATASETS_DIR}"

echo "==> Running 2-GPU disaggregation smoke test in ${VIME_IMAGE}"
echo "    vime repo : ${VIME_REPO}"
echo "    models    : ${VIME_MODELS_DIR}"
echo "    datasets  : ${VIME_DATASETS_DIR}"
echo "    GPUs      : ${CUDA_VISIBLE_DEVICES}"

docker run --rm -it \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  -e PYTHONUNBUFFERED=1 \
  -e http_proxy="${http_proxy:-}" \
  -e https_proxy="${https_proxy:-}" \
  -e HTTP_PROXY="${HTTP_PROXY:-}" \
  -e HTTPS_PROXY="${HTTPS_PROXY:-}" \
  -e SKIP_MODELSCOPE_INSTALL="${SKIP_MODELSCOPE_INSTALL:-0}" \
  -v "${VIME_REPO}:/root/vime" \
  -v "${VIME_MODELS_DIR}:/root/models" \
  -v "${VIME_DATASETS_DIR}:/root/datasets" \
  -w /root/vime \
  "${VIME_IMAGE}" \
  bash -lc '
set -euo pipefail

if [[ "${SKIP_MODELSCOPE_INSTALL:-0}" != "1" ]]; then
  pip install -q modelscope
fi

pip install -q -e /root/vime --no-deps

python tests/run_disaggregate_2gpu.py
'
