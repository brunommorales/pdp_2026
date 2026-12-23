#!/usr/bin/env bash
# Encadeia a explicabilidade sem supervisão (roda no login em segundo plano):
#   1. a B3 de uma arquitetura termina -> retreina, nela, as 5 versoes PT/hibridas/RETFound
#   2. pesos prontos                  -> mapas + analise (parcial, 5 versoes)
#   3. a bateria INTEIRA termina      -> patch do motor TF -> retreina as 2 versoes TF
#      (desde 14/11/2026 o `patch_tf.py --aplica` espera tambem o ultimo job da B4/B5 -- 2 e 6
#      GPUs -- comecar: nenhuma execucao da bateria ve o motor mudado; liberar: --aplica --agora)
#   4. pesos TF prontos               -> mapas + analise (completa, 7 versoes)
# Retreino que sair da fila sem pesos e ressubmetido ate 2 vezes; depois a agenda para e avisa.
#   nohup setsid v2/xai/agenda_xai.sh >> logs/agenda_xai.log 2>&1 < /dev/null &
#   parar: kill $(cut -d' ' -f2 v2/xai/agenda_xai.pid)
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." || exit 1
PID_F=v2/xai/agenda_xai.pid
echo "$(hostname) $$" > "${PID_F}"
trap 'rm -f "${PID_F}"' EXIT
ts() { date '+%F %T'; }
PT=pytorch_base,pytorch_opt,hybrid,hybrid_opt,retfound_green
TF=tensorflow_base,tensorflow_opt
ESPERA="${ESPERA:-900}"
echo "[$(ts)] agenda da explicabilidade iniciada (login $(hostname), pid $$)"

espera_treino() {   # arq lista
  local arq=$1 lista=$2 tent=0
  until python3 v2/xai/estado.py treino-pronto "${arq}" "${lista}" 2> /dev/null; do
    if [[ -z "$(squeue -u "${USER}" -h -o %j 2> /dev/null | grep '^xai_')" ]] && squeue -u "${USER}" -h > /dev/null 2>&1; then
      tent=$((tent + 1))
      if (( tent > 2 )); then
        echo "[$(ts)] ERRO: retreino de ${lista} saiu da fila sem pesos 3 vezes; ver logs/xai_*.out"; exit 1
      fi
      echo "[$(ts)] retreino sem pesos e fora da fila; ressubmetendo (tentativa ${tent})"
      python3 v2/xai/treino_xai.py --arch "${arq}" --abordagens "${lista}"
    fi
    sleep "${ESPERA}"
  done
}

# 1
ARQ=""
while [[ -z "${ARQ}" ]]; do
  for a in gh200 h100; do
    if python3 v2/xai/estado.py arq-pronta "${a}" 2> /dev/null; then ARQ="${a}"; break; fi
  done
  [[ -n "${ARQ}" ]] || sleep "${ESPERA}"
done
echo "[$(ts)] B3 da ${ARQ} terminou: retreino de ${PT}"
python3 v2/xai/treino_xai.py --arch "${ARQ}" --abordagens "${PT}"
# 2
espera_treino "${ARQ}" "${PT}"
echo "[$(ts)] pesos prontos: mapas + analise parcial -> $(sbatch -p "ict-${ARQ}" v2/xai/roda_mapas.srm 2>&1)"
# 3
until python3 v2/baterias/bateria.py concluida 2> /dev/null; do sleep "${ESPERA}"; done
echo "[$(ts)] bateria inteira terminou: $(python3 v2/xai/patch_tf.py --aplica 2>&1)"
grep -q HCPA_WEIGHTS_OUT v2/engine/train_tf.py || { echo "[$(ts)] ERRO: patch TF nao aplicado; TF fica de fora"; exit 1; }
python3 v2/xai/treino_xai.py --arch "${ARQ}" --abordagens "${TF}"
# 4
espera_treino "${ARQ}" "${TF}"
until [[ -z "$(squeue -u "${USER}" -h -n xai_mapas 2> /dev/null)" ]]; do sleep "${ESPERA}"; done
echo "[$(ts)] pesos TF prontos: mapas + analise completa -> $(sbatch -p "ict-${ARQ}" v2/xai/roda_mapas.srm 2>&1)"
echo "[$(ts)] agenda concluida; resultado em v2/xai/saida/RELATORIO_XAI.md quando o job terminar"
