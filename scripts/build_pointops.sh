#!/usr/bin/env bash
set -euo pipefail

# Builds the pointops CUDA extension into the pixi environment.
#
# pointops is not a [tool.pixi.pypi-dependencies] entry: its setup.py imports
# torch at build time, and pixi/uv can need to run that setup.py to discover
# pointops' own metadata *before* it has installed anything (a plain re-solve
# of this project's lock reproduces this as "ModuleNotFoundError: No module
# named 'torch'", even though pinning torch as an explicit indexed dependency
# does not fix it). Building it as a task instead runs after `pixi install`
# has already populated the environment, so torch is guaranteed present.
#
#   pixi run build_pointops                              # portable multi-arch build
#   POINTOPS_CUDA_ARCH_LIST="8.6" pixi run build_pointops # single arch, builds faster
#
# The default arch list covers Turing through Hopper and ends in +PTX so later
# GPUs JIT rather than fail outright; it does not go past 9.0 because this
# project's CUDA 12.6 toolkit cannot target Blackwell (compute_100/120). It
# must be set explicitly: conda's cuda-nvcc activation otherwise exports its
# own list containing 10.1/12.0, which torch does not know and rejects with
# "Unknown CUDA arch".

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
POINTOPS_DIR="${PROJECT_ROOT}/libs/pointops"

export TORCH_CUDA_ARCH_LIST="${POINTOPS_CUDA_ARCH_LIST:-7.5;8.0;8.6;8.9;9.0+PTX}"
printf '[build_pointops] building for arch list: %s\n' "${TORCH_CUDA_ARCH_LIST}"

# setuptools reuses object files in build/, and would silently relink the
# previously compiled archs instead of honouring a changed arch list.
rm -rf "${POINTOPS_DIR}/build" "${POINTOPS_DIR}/pointops.egg-info"

python -m pip install --no-build-isolation --no-deps --force-reinstall --no-cache-dir "${POINTOPS_DIR}"

python - <<'PY'
import torch  # noqa: F401  (loads libc10 before the extension)
import pointops._C as ext
print(f"[build_pointops] installed {ext.__file__}")
PY
