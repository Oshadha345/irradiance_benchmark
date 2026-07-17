#!/usr/bin/env bash
set -euo pipefail

: "${HF_REPO_ID:?Set HF_REPO_ID to your Hugging Face namespace and model repository, for example username/irradiance-benchmark}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RELEASE_DIR="${RELEASE_DIR:-${ROOT_DIR}/.hf_release/irradiance-benchmark}"
HF_PRIVATE="${HF_PRIVATE:-1}"

if [[ ! -f "${RELEASE_DIR}/README.md" || ! -f "${RELEASE_DIR}/manifest.json" ]]; then
  echo "Release is not staged at ${RELEASE_DIR}. Run prepare_release.py first." >&2
  exit 1
fi

hf auth whoami

visibility_flag="--private"
if [[ "${HF_PRIVATE}" == "0" ]]; then
  visibility_flag="--public"
fi

hf repos create "${HF_REPO_ID}" --repo-type model "${visibility_flag}" --exist-ok

export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
hf upload "${HF_REPO_ID}" "${RELEASE_DIR}" . \
  --repo-type model \
  --commit-message "Release MERCon 2026 camera-ready checkpoints"

echo "Published release: https://huggingface.co/${HF_REPO_ID}"
