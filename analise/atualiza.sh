#!/usr/bin/env bash
# Regenera o relatorio da bateria de hora em hora (ate a bateria terminar).
cd "$(dirname "$0")/../.." || exit 1
echo $$ > v2/analise/atualiza.pid
while true; do
  v2/tools/incontainer.sh pt python3 /v2/analise/relatorio.py > logs/analise_relatorio.log 2>&1
  python3 v2/baterias/bateria.py concluida && break
  sleep 3600
done
rm -f v2/analise/atualiza.pid
