#!/usr/bin/env bash
# Mantem a bateria v2 alimentada (lancamento gradual, 1 job = 1 celula com 10 execucoes).
# No login:   nohup v2/baterias/vigia.sh > /dev/null 2>&1 &
# Parar:      kill $(cat v2/baterias/vigia.pid)
# Log:        logs/bateria_vigia.log     Estado: python3 v2/baterias/bateria.py status
cd "$(dirname "$0")/../.." || exit 1
LOG=logs/bateria_vigia.log
echo $$ > v2/baterias/vigia.pid
echo "[$(date '+%F %T')] vigia iniciado (pid $$)" >> "${LOG}"
while true; do
  python3 v2/baterias/bateria.py submeter >> "${LOG}" 2>&1
  if python3 v2/baterias/bateria.py concluida >> "${LOG}" 2>&1; then
    echo "[$(date '+%F %T')] bateria concluida; vigia encerrado" >> "${LOG}"; break
  fi
  sleep "${INTERVALO:-600}"
done
rm -f v2/baterias/vigia.pid
