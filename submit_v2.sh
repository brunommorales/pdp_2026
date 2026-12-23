#!/usr/bin/env bash
# Submete celulas da bateria v2.
#   v2/submit_v2.sh <arch gh200|h100> <ngpus> <approach...>
# Variaveis: DATASET (all-tfrec-v2), RUN_START/RUN_END (0/0), EPOCHS (200), LR_SCALE (sqrt),
#            TIME (hh:mm:ss, default por escala), DEV=1 (filas *_dev, 20 min), TAG_SUFFIX,
#            EXTRA_ARGS, EXCLUSIVE=1 (no exclusivo), SUBMIT=0 (so imprime).
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHN="${1:?gh200|h100}"; NG="${2:?ngpus}"; shift 2
APPS=("$@"); [[ ${#APPS[@]} -gt 0 ]] || APPS=(pytorch_base pytorch_opt tensorflow_base tensorflow_opt hybrid hybrid_opt retfound_green)
GPN_MAX=4
if (( NG <= GPN_MAX )); then NN=1; GPN=${NG}; else NN=$(( (NG + GPN_MAX - 1) / GPN_MAX )); GPN=$(( NG / NN )); fi
(( NN * GPN == NG )) || { echo "NGPUS=${NG} nao divide em ${NN} nos"; exit 2; }
if [[ "${DEV:-0}" == "1" ]]; then PART="${ARCHN}_dev"; else PART="ict-${ARCHN}"; fi
# Memoria por CPU (x12 CPUs por GPU). DDR precisa de mais: o cache decodificado do
# treino (16 GB a 299 px; 27 GB a 392 px) fica no page cache, que conta no cgroup.
if [[ "${DATASET:-all-tfrec-v2}" == ddr_eyepacs ]]; then
  case "${ARCHN}" in gh200) MEM="${SD_MEM_PER_CPU:-6000M}" ;; h100) MEM="${SD_MEM_PER_CPU:-8000M}" ;; esac
else
  case "${ARCHN}" in gh200) MEM="${SD_MEM_PER_CPU:-2900M}" ;; h100) MEM="${SD_MEM_PER_CPU:-7000M}" ;; esac
fi
TIME="${TIME:-$( [[ "${DEV:-0}" == "1" ]] && echo 00:20:00 || echo 06:00:00 )}"
# Nos degradados: mesma lista mantida pela bateria antiga (logs/nos_degradados.txt).
SD_EXCLUDE="${SD_EXCLUDE:-$(grep -oE '^sdumont[0-9a-z]+' "${PROJECT_DIR}/logs/nos_degradados.txt" 2>/dev/null | sort -u | tr '\n' ',' | sed 's/,$//')}"
for ap in "${APPS[@]}"; do
  [[ -f "${PROJECT_DIR}/v2/approaches/${ap}.env" ]] || { echo "abordagem desconhecida: ${ap}"; exit 2; }
  cmd=(sbatch --parsable -p "${PART}" -A avalgpu -J "${JOB_NAME:-h2_${ap}_${NG}g${TAG_SUFFIX:+_${TAG_SUFFIX}}}"
       --nodes="${NN}" --ntasks-per-node=1 --gpus-per-node="${GPN}" --cpus-per-gpu="${CPUS_PER_GPU:-12}"
       --mem-per-cpu="${MEM}" --time="${TIME}" --chdir="${PROJECT_DIR}"
       ${EXCLUSIVE:+--exclusive} ${SD_EXCLUDE:+--exclude="${SD_EXCLUDE}"}
       --export=ALL,PROJECT_DIR="${PROJECT_DIR}",APPROACH="${ap}",DATASET="${DATASET:-all-tfrec-v2}",NGPUS="${NG}",RUN_START="${RUN_START:-0}",RUN_END="${RUN_END:-0}",EPOCHS="${EPOCHS:-200}",LR_SCALE="${LR_SCALE:-sqrt}",TAG_SUFFIX="${TAG_SUFFIX:-}",EXTRA_ARGS="${EXTRA_ARGS:-}",SEEDS_FILE="${SEEDS_FILE:-}",RESULTS_ROOT="${RESULTS_ROOT:-results}"
       "${PROJECT_DIR}/v2/run_v2.srm")
  if [[ "${SUBMIT:-1}" == "1" ]]; then echo "${ap}: job $("${cmd[@]}")"; else printf '%q ' "${cmd[@]}"; echo; fi
done
