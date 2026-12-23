#!/usr/bin/env bash
# Roda um comando dentro do container da bateria v2, com os mesmos binds do job.
#   v2/tools/incontainer.sh pt python3 /v2/tests/test_engine.py
#   srun -p h100_dev -A avalgpu --gpus=1 ... v2/tools/incontainer.sh tf python3 ...
# EXTRA_BINDS="a:b c:d" acrescenta binds; EXTRA_PYTHONPATH prefixa o PYTHONPATH.
set -euo pipefail
FW="${1:?pt|tf}"; shift
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ARCH="$(uname -m)"
SIF_DIR="${PROJECT_DIR}/containers/${ARCH}"
case "${FW}" in
  pt) SIF="${SIF_DIR}/hcpa-pt.sif"; SITE="${SIF_DIR}/site-pt" ;;
  tf) SIF="${SIF_DIR}/hcpa-tf.sif"; SITE="${SIF_DIR}/site-tf" ;;
  *) echo "framework invalido: ${FW}"; exit 2 ;;
esac
CACHE="${HCPA_V2_CACHE:-${PROJECT_DIR}/v2/.cache/${ARCH}}"
mkdir -p "${CACHE}"/{inductor,triton,xla,tmp}
BINDS=(--bind "${PROJECT_DIR}/v2:/v2" --bind "${PROJECT_DIR}:/hcpa:ro"
       --bind "${PROJECT_DIR}/weights_cache:/w:ro" --bind "${SITE}:/opt/site:ro"
       --bind "${SIF_DIR}/ldextra:/opt/ldextra:ro" --bind "${CACHE}:/cc"
       --bind "${PROJECT_DIR}/data:/data:ro")
for b in ${EXTRA_BINDS:-}; do BINDS+=(--bind "${b}"); done
exec singularity exec --nv --cleanenv "${BINDS[@]}" \
  --env PYTHONPATH="${EXTRA_PYTHONPATH:+${EXTRA_PYTHONPATH}:}/opt/site:/v2/engine" \
  --env HOME=/cc/tmp --env TMPDIR=/cc/tmp --env MPLCONFIGDIR=/cc/tmp \
  --env HF_HOME=/w/hf --env HF_HUB_OFFLINE=1 --env KERAS_HOME=/w/keras \
  --env TORCHINDUCTOR_CACHE_DIR=/cc/inductor --env TRITON_CACHE_DIR=/cc/triton \
  --env TRITON_LIBCUDA_PATH=/opt/ldextra \
  --env LD_LIBRARY_PATH=/opt/ldextra:/usr/local/cuda/compat/lib:/usr/local/nvidia/lib64 \
  --env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
  --env TF_CPP_MIN_LOG_LEVEL=2 --env KERAS_BACKEND=tensorflow \
  --env HCPA_LOCAL_TEST=1 \
  "${SIF}" bash -c '[ -f /etc/shinit_v2 ] && . /etc/shinit_v2 >/dev/null 2>&1; exec "$@"' _ "$@"
