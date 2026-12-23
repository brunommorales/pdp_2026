#!/usr/bin/env bash
# Alimentador de uma etapa da bateria v2. Chamado por v2/run_b2.sh ... v2/run_b5.sh:
#   v2/baterias/alimenta.sh <B1|B2|B3|B4|B5> [iniciar|status|verificar|parar|reabrir]
# B4 (2 GPUs) e B5 (6 GPUs = 2 nos x 3) vem depois de B1..B3 na ordem do bateria.py; o
# alimentador "B5" termina o que faltar de B1..B4 e depois lanca a B5.
#
# "run_bK" termina o que faltar de B1..B(K-1) e depois lanca B(K), na ordem e com as
# regras de sempre (bateria.py): 1 celula = 10 execucoes lancadas juntas, cota de 16 GPUs
# (run+pend) por fila, celulas mais longas primeiro, relanca bloco incompleto, FALHA apos
# 3 jobs sem progresso. Pode rodar junto com o vigia geral ou com o outro run_bK, inclusive
# em outro login: o ciclo de submissao e protegido por trava, nenhuma celula sai em dobro.
set -uo pipefail
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
ALVO="${1:-}"; shift || true
ACAO="${1:-iniciar}"
cd "$(dirname "${SELF}")/../.." || exit 1
case "${ALVO}" in
  B1) NOME=B1_1gpu; NG=1; ANTES="" ;;
  B2) NOME=B2_4gpu; NG=4; ANTES="B1" ;;
  B3) NOME=B3_8gpu; NG=8; ANTES="B1 e B2" ;;
  B4) NOME=B4_2gpu; NG=2; ANTES="B1, B2 e B3" ;;
  B5) NOME=B5_6gpu; NG=6; ANTES="B1 a B3"; JUNTO=" junto com a B4_2gpu (B4 preenche as 2 GPUs que a B5 deixa livres)" ;;
  *) echo "uso: $0 B1|B2|B3|B4|B5 [iniciar|status|verificar|parar|reabrir]"; exit 2 ;;
esac
alvo="$(tr '[:upper:]' '[:lower:]' <<< "${ALVO}")"
CHAMADA="v2/run_${alvo}.sh"
INTERVALO="${INTERVALO:-600}"
LOG="logs/run_${alvo}.log"
VIVO="v2/baterias/run_${alvo}.vivo"          # "login pid epoca" do ultimo ciclo
PY=(env BATERIA_ATE="${ALVO}" python3 v2/baterias/bateria.py)
MIN_LIVRE_GB="${MIN_LIVRE_GB:-3}"              # abaixo disso nao submete (job falharia ao gravar)
ts() { date '+%F %T'; }
livre_gb() { df -BG --output=avail . 2> /dev/null | tail -1 | tr -dc '0-9'; }
mkdir -p logs

# ---------------------------------------------------------------- vivo?
le_vivo() { VH=""; VP=""; VT=0; [[ -f "${VIVO}" ]] && read -r VH VP VT < "${VIVO}"; VT="${VT:-0}"; }
alimentador_vivo() {
  le_vivo
  [[ -n "${VH}" ]] || return 1
  if [[ "${VH}" == "$(hostname)" ]]; then kill -0 "${VP}" 2>/dev/null; return; fi
  (( $(date +%s) - VT < 2 * INTERVALO + 300 ))   # outro login: vale o batimento
}

# ---------------------------------------------------------------- verificacao
verificar() {
  local erros=0 a fw d f arch cmd out
  falta() { echo "  [FALTA] $*"; erros=$((erros + 1)); }
  echo "== verificacao para ${NOME} ($(ts), login $(hostname))"
  for c in sbatch squeue sacct python3 singularity sha256sum; do
    command -v "${c}" > /dev/null || falta "comando ${c}"
  done
  squeue -u "${USER}" -h > /dev/null 2>&1 || falta "squeue nao respondeu (Slurm fora do ar? tente mais tarde)"
  # o experimento tem de rodar com o MESMO codigo da B1 (comparabilidade entre escalas)
  if sha256sum --quiet -c v2/baterias/codigo_referencia.sha256 > /dev/null 2>&1; then
    echo "  codigo (motor, abordagens, run_v2.srm, sementes) identico ao da B1: ok"
  else
    echo "  [ERRO] codigo do experimento DIFERE do usado na B1:"
    sha256sum --quiet -c v2/baterias/codigo_referencia.sha256 2>&1 | sed 's/^/      /'
    if grep -q HCPA_WEIGHTS_OUT v2/engine/train_tf.py 2> /dev/null; then
      echo "      train_tf.py esta com o patch da explicabilidade (v2/xai/patch_tf.py --aplica)."
      echo "      Depois que o retreino TF da XAI terminar: python3 v2/xai/patch_tf.py --reverte"
    fi
    if [[ "${FORCAR:-0}" == "1" ]]; then echo "      FORCAR=1: seguindo assim mesmo"; else erros=$((erros + 1)); fi
  fi
  [[ -x v2/submit_v2.sh && -f v2/run_v2.srm ]] || falta "v2/submit_v2.sh ou v2/run_v2.srm"
  (( $(grep -c '^[0-9]' v2/baterias/sementes.txt 2> /dev/null || echo 0) >= 10 )) || falta "10 sementes em v2/baterias/sementes.txt"
  for a in aarch64 x86_64; do
    for fw in pt tf; do
      [[ -s "containers/${a}/hcpa-${fw}.sif" ]] || falta "containers/${a}/hcpa-${fw}.sif"
      [[ -d "containers/${a}/site-${fw}" ]] || falta "containers/${a}/site-${fw}"
    done
    [[ -d "containers/${a}/ldextra" ]] || falta "containers/${a}/ldextra"
  done
  for d in data/all-tfrec-v2 data/ddr_eyepacs weights_cache/hf weights_cache/keras; do
    [[ -n "$(ls -A "${d}" 2> /dev/null)" ]] || falta "${d}"
  done
  for f in weights_cache/cvt/cvt-13-384-22k/pytorch_model.bin retfound_green/weights/retfoundgreen_statedict.pth; do
    [[ -s "${f}" ]] || falta "${f}"
  done
  # o Slurm aceita o pedido desta escala? (sbatch --test-only: nao cria job)
  for arch in gh200 h100; do
    cmd="$(SUBMIT=0 DATASET=ddr_eyepacs JOB_NAME="teste_${alvo}" TIME=08:00:00 v2/submit_v2.sh "${arch}" "${NG}" tensorflow_base 2>&1 | tail -1)"
    if [[ "${cmd}" == sbatch* ]] && out="$(eval "${cmd/sbatch --parsable/sbatch --test-only}" 2>&1)"; then
      echo "  pedido de ${NG} GPU(s) na ${arch} aceito pelo Slurm: ok"
    else
      falta "pedido de ${NG} GPU(s) na ${arch} recusado: $(tail -1 <<< "${out:-${cmd}}")"
    fi
  done
  local livre; livre="$(livre_gb)"
  if (( livre < MIN_LIVRE_GB )); then
    falta "espaco: so ${livre} GB livres em /petrobr (minimo ${MIN_LIVRE_GB} GB)"
  elif (( livre < 8 )); then
    echo "  [AVISO] so ${livre} GB livres em /petrobr (a bateria inteira usa ~8-10 GB)"
  else
    echo "  espaco livre em /petrobr: ${livre} GB: ok"
  fi
  if (( erros == 0 )); then echo "  tudo certo"; else echo "  ${erros} problema(s): corrija e rode de novo"; fi
  return $(( erros > 0 ))
}

# ---------------------------------------------------------------- status
status() {
  echo "== $(ts)   ${CHAMADA}: alvo ${NOME} (completa B1..${ALVO})"
  if alimentador_vivo; then
    echo "alimentador ${CHAMADA}: RODANDO (login ${VH}, pid ${VP}, ultimo ciclo ha $(( ($(date +%s) - VT) / 60 )) min)"
  else
    echo "alimentador ${CHAMADA}: parado"
  fi
  local m=$(( ($(date +%s) - $(stat -c %Y v2/baterias/estado.json 2> /dev/null || echo 0)) / 60 ))
  echo "ultimo ciclo de qualquer alimentador (vigia, run_b2..run_b5): ha ${m} min$( (( m > 25 )) && echo '   <-- NENHUM alimentador ativo: rode '"${CHAMADA}")"
  "${PY[@]}" status
  echo
  echo "jobs da bateria que terminaram com erro nas ultimas 48 h (FAILED/TIMEOUT/NODE_FAIL/OOM):"
  sacct -u "${USER}" -X -n -S "$(date -d '-2 days' '+%F')" -o JobID,JobName%42,State%14,Elapsed,NodeList%24 2> /dev/null \
    | grep h2b_ | grep -E 'FAILED|TIMEOUT|NODE_FAIL|OUT_OF_ME' || echo "  nenhum"
}

# ---------------------------------------------------------------- laco (segundo plano)
gera_relatorio() {
  timeout 3600 v2/tools/incontainer.sh pt python3 /v2/analise/relatorio.py > logs/analise_relatorio.log 2>&1
}
laco() {
  echo "$(hostname) $$ $(date +%s)" > "${VIVO}"
  trap 'le_vivo; [[ "${VP}" == "$$" ]] && rm -f "${VIVO}"; echo "[$(ts)] alimentador encerrado (pid $$)"' EXIT
  trap 'exit 143' TERM INT
  echo "[$(ts)] alimentador ${NOME} iniciado (login $(hostname), pid $$, ciclo de ${INTERVALO} s)"
  local rel=""
  while true; do
    echo "$(hostname) $$ $(date +%s)" > "${VIVO}"
    if (( $(livre_gb) < MIN_LIVRE_GB )); then
      echo "[$(ts)] ESPACO BAIXO: $(livre_gb) GB livres em /petrobr; submissoes pausadas ate liberar espaco"
    else
      "${PY[@]}" submeter || echo "[$(ts)] ciclo de submissao falhou (rc=$?); nova tentativa no proximo ciclo"
    fi
    "${PY[@]}" concluida && break
    # relatorio de analise de hora em hora: se o atualiza.sh parou (log sem mudar ha 2 h),
    # este alimentador assume a tarefa
    if [[ -z "${rel}" ]] || ! kill -0 "${rel}" 2> /dev/null; then
      if (( $(date +%s) - $(stat -c %Y logs/analise_relatorio.log 2> /dev/null || echo 0) > 7200 )); then
        gera_relatorio & rel=$!
      fi
    fi
    sleep "${INTERVALO}" & wait $!
  done
  echo "[$(ts)] ${NOME}: tudo pronto ou em FALHA e nada mais na fila; gerando relatorio final"
  [[ -n "${rel}" ]] && wait "${rel}" 2> /dev/null
  if gera_relatorio; then echo "[$(ts)] relatorio: v2/analise/saida/"; else echo "[$(ts)] relatorio falhou: ver logs/analise_relatorio.log"; fi
  "${PY[@]}" status
  if "${PY[@]}" status | grep -q FALHA; then
    echo "[$(ts)] ATENCAO: ha blocos em FALHA (acima). Depois de corrigir a causa: ${CHAMADA} reabrir && ${CHAMADA}"
  fi
}

# ---------------------------------------------------------------- acoes
case "${ACAO}" in
  iniciar)
    if alimentador_vivo; then
      echo "${CHAMADA} ja esta rodando (login ${VH}, pid ${VP}); nada a fazer. Acompanhe: ${CHAMADA} status"
      exit 0
    fi
    verificar || { echo "nao iniciado. (FORCAR=1 ${CHAMADA} ignora so a checagem de codigo)"; exit 1; }
    if "${PY[@]}" concluida 2> /dev/null; then
      echo "${NOME} (e as anteriores) ja estao completas; nada a lancar."
      exit 0
    fi
    _RUNB=1 nohup setsid "${SELF}" "${ALVO}" laco >> "${LOG}" 2>&1 < /dev/null &
    sleep 3
    if alimentador_vivo; then
      echo
      echo "alimentador iniciado em segundo plano (login ${VH}, pid ${VP}); sobrevive ao logout."
      echo "  ordem: ${ANTES:+termina o que faltar de ${ANTES} e depois }lanca ${NOME}${JUNTO:-}; para sozinho quando acabar"
      echo "  log:        ${LOG}"
      echo "  andamento:  ${CHAMADA} status"
      echo "  parar:      ${CHAMADA} parar   (jobs ja submetidos continuam)"
    else
      echo "falhou ao iniciar; ultimas linhas de ${LOG}:"; tail -20 "${LOG}"; exit 1
    fi
    ;;
  laco)
    [[ "${_RUNB:-}" == "1" ]] || { echo "uso interno; rode ${CHAMADA}"; exit 2; }
    laco ;;
  status) status ;;
  verificar)
    verificar
    echo; echo "simulacao do proximo ciclo (nada e submetido):"
    "${PY[@]}" submeter --dry | sed 's/^/  /'
    echo "  (vazio = a cota de 16 GPUs por fila ja esta ocupada ou nao ha nada pendente)" ;;
  parar)
    if ! alimentador_vivo; then echo "${CHAMADA} nao esta rodando"; exit 0; fi
    if [[ "${VH}" != "$(hostname)" ]]; then
      echo "o alimentador roda no login ${VH} (pid ${VP}): entre nele (ssh ${VH}) e rode '${CHAMADA} parar'"; exit 1
    fi
    kill "${VP}" && echo "alimentador (pid ${VP}) parado; os jobs ja submetidos continuam na fila" ;;
  reabrir)
    python3 v2/baterias/bateria.py reabrir "${ALVO}"
    alimentador_vivo || echo "o alimentador esta parado: rode ${CHAMADA} para relancar os blocos reabertos" ;;
  *) echo "acao desconhecida: ${ACAO} (iniciar|status|verificar|parar|reabrir)"; exit 2 ;;
esac
