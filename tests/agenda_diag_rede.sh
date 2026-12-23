#!/usr/bin/env bash
# Espera a bateria inteira terminar e submete o teste de rede entre nos (uma vez em cada
# arquitetura). Roda sozinho no login, em segundo plano.
#   nohup setsid v2/tests/agenda_diag_rede.sh >> logs/agenda_diag_rede.log 2>&1 < /dev/null &
#   parar: kill $(cut -d' ' -f2 v2/tests/agenda_diag_rede.pid)
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." || exit 1
PID_F=v2/tests/agenda_diag_rede.pid
echo "$(hostname) $$" > "${PID_F}"
trap 'rm -f "${PID_F}"' EXIT
echo "[$(date '+%F %T')] aguardando a bateria terminar (login $(hostname), pid $$)"
until python3 v2/baterias/bateria.py concluida 2> /dev/null; do sleep 900; done
for p in ict-gh200 ict-h100; do
  echo "[$(date '+%F %T')] ${p}: $(sbatch -p "${p}" v2/tests/diag_rede.srm 2>&1)"
done
echo "[$(date '+%F %T')] submetido; resultados em logs/diag_rede_<job>.out"
