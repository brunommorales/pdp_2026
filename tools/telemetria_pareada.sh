#!/usr/bin/env bash
# Ablacao PAREADA do custo da telemetria: mesma alocacao, mesma GPU, mesmas sementes,
# alternando amostragem NVML ligada/desligada (ON, OFF, ON, OFF). Sem o pareamento, a
# variacao entre nos (~20% medida) engole o efeito -- foi o que aconteceu na 1a tentativa.
# Uso: sbatch ... v2/tools/telemetria_pareada.sh   (APPROACH, EPOCHS no ambiente)
set -euo pipefail
cd "${PROJECT_DIR:?}"
export DATASET="${DATASET:-all-tfrec-v2}" NGPUS=1 LR_SCALE=sqrt RESULTS_ROOT=results EXTRA_ARGS="" SEEDS_FILE=""
for i in 0 1; do
  HCPA_GPU_SAMPLE_MS="" TAG_SUFFIX="telemON-incep" RUN_START=$i RUN_END=$i bash v2/run_v2.srm
  HCPA_GPU_SAMPLE_MS=0  TAG_SUFFIX="telemOFF-incep" RUN_START=$i RUN_END=$i bash v2/run_v2.srm
done
