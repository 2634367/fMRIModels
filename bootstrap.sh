#!/usr/bin/env bash
# Set up fMRIModels on a new machine: uv, the Python environment, config.yaml, then a health check.
#   ./bootstrap.sh            local running (torch + transformers + airllm) and Modal
#   ./bootstrap.sh --no-run   only listing/downloading (no torch), plus Modal
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv (https://docs.astral.sh/uv/)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

extras=(--extra modal)
[[ "${1:-}" == "--no-run" ]] || extras+=(--extra run --extra lowmem)
uv sync "${extras[@]}"

if [[ ! -f config.yaml ]]; then
  cp config.example.yaml config.yaml
  chmod 600 config.yaml
  echo
  echo "created config.yaml: fill in hf.token (and modal tokens, or run 'uv run modal setup'),"
  echo "and set cache_dir to the disk that should hold the weights. Then rerun this script."
  exit 0
fi
chmod 600 config.yaml

uv run fmm doctor
echo
echo "next: uv run fmm list      then: uv run fmm download --all"
