#!/usr/bin/env bash
# Espera os smokes de validacao (DDR, TF no H100, 4 GPUs) e so entao inicia o vigia.
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/bateria_vigia.log
JOBS="${SMOKE_JOBS:?}"
echo "[$(date '+%F %T')] gatilho: esperando smokes ${JOBS}" >> "${LOG}"
while squeue -h -j "${JOBS}" 2>/dev/null | grep -q .; do sleep 120; done
ok=1
for d in v2/results/tensorflow_opt/nvidia-h100-80gb-hbm3_1gpu_ddr_eyepacs_smoke \
         v2/results/pytorch_opt/nvidia-h100-80gb-hbm3_1gpu_ddr_eyepacs_smoke \
         v2/results/retfound_green/nvidia-h100-80gb-hbm3_1gpu_ddr_eyepacs_smoke \
         v2/results/tensorflow_base/nvidia-h100-80gb-hbm3_4gpu_all-tfrec-v2_smoke \
         v2/results/hybrid_opt/nvidia-h100-80gb-hbm3_4gpu_all-tfrec-v2_smoke \
         v2/results/retfound_green/nvidia-gh200-120gb_1gpu_ddr_eyepacs_smoke; do
  if grep -hq ",final_test," "${d}"/run_0/*.csv 2>/dev/null; then
    echo "[$(date '+%F %T')] smoke OK    ${d}" >> "${LOG}"
  else
    echo "[$(date '+%F %T')] smoke FALHOU ${d}" >> "${LOG}"; ok=0
  fi
done
if (( ok )); then
  echo "[$(date '+%F %T')] todos os smokes OK -> iniciando vigia" >> "${LOG}"
  exec v2/baterias/vigia.sh
else
  echo "[$(date '+%F %T')] smoke com falha: bateria NAO iniciada (corrigir e rodar nohup v2/baterias/vigia.sh &)" >> "${LOG}"
fi
