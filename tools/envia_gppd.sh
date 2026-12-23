#!/usr/bin/env bash
# Envia o codigo da v2 e os resultados COMPLETOS da bateria para o GPPD (copia; o SDumont
# continua com tudo -- o alimentador conta as execucoes prontas AQUI para decidir o que
# relancar, e a analise da B2/B3 usa a B1).
#
#   v2/tools/envia_gppd.sh                         # codigo + execucoes completas de B1..B5 (as que existirem)
#   BATERIAS="B1_1gpu" v2/tools/envia_gppd.sh      # so a B1
#   DRY=1 v2/tools/envia_gppd.sh                   # simula
#
# Destino (home remoto, alias `gppd` do ~/.ssh/config; a conexao so existe SDumont -> GPPD):
#   ~/projects/hcpa/v2/                                   codigo (sem resultados nem caches)
#   ~/projects/hcpa/new_results/sdumont/<B>/<abordagem>/<gpu>_<N>gpu_<dataset>/run_<k>/
#   ~/projects/hcpa/new_results/sdumont/analise/          relatorio.md + CSVs da analise
#   ~/projects/hcpa/new_results/sdumont/diagnosticos/     perfil Nsight, ligacao entre GPUs, testes (ACHADOS_PERFIL.txt)
#                                                         rank0/ = teste do rank 0 (secao 10 do ACHADOS)
#   ~/projects/hcpa/new_results/sdumont/MANIFEST.md       descricao do layout
#   ~/projects/hcpa/new_results/sdumont/old_results/      bateria antiga (arquivada em 12/11/2026)
# Execucao completa = CSV com a linha final_test (mesmo criterio do bateria.py); execucao
# em andamento nunca sobe pela metade. Nada e apagado do lado de la (sem --delete).
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
GPPD="${GPPD:-gppd}"
REMOTO="${REMOTO:-projects/hcpa}"
BATERIAS="${BATERIAS:-B1_1gpu B2_4gpu B3_8gpu B4_2gpu B5_6gpu}"
CTL="${TMPDIR:-/tmp}/envia_gppd_$$.sock"
SSH=(ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPath="${CTL}" -o ControlPersist=120)
LISTA="$(mktemp)"
trap '"${SSH[@]}" -O exit "${GPPD}" 2> /dev/null || true; rm -f "${CTL}" "${LISTA}"' EXIT
OPTS=(-a --mkpath -e "${SSH[*]}")
[[ "${DRY:-0}" == "1" ]] && OPTS+=(--dry-run --itemize-changes)

echo "== codigo -> ${GPPD}:~/${REMOTO}/v2/"
rsync "${OPTS[@]}" \
  --exclude='/bateria/' --exclude='/results/' --exclude='/testes_pre_bateria/' --exclude='/.cache/' \
  --exclude='/analise/cache/' --exclude='/analise/saida/' --exclude='/analise/saida_testes/' \
  --exclude='__pycache__/' --exclude='*.pyc' --exclude='*.pid' --exclude='*.vivo' \
  --exclude='/baterias/estado.json*' --exclude='/baterias/.trava_submeter/' \
  --exclude='/xai/pesos/' --exclude='/xai/saida/' --exclude='/xai/treino/' --exclude='/xai/teste/' \
  --exclude='/cruzado/pesos/' --exclude='/cruzado/saida/' --exclude='/cruzado/treino/' \
  --exclude='/artigo_pdp2027/' --exclude='/artigo_pdp2027_historico/' --exclude='/dissertacao/' \
  --exclude='/dissertacao_historico/' --exclude='/revisao/' --exclude='/relatorio_clock_gh200/' \
  v2/ "${GPPD}:${REMOTO}/v2/"

echo "== execucoes completas (${BATERIAS})"
python3 - "${BATERIAS}" > "${LISTA}" <<'EOF'
import glob, os, sys
for b in sys.argv[1].split():
    for d in sorted(glob.glob(f"v2/bateria/{b}/*/*/run_*")):
        for f in glob.glob(d + "/*.csv"):
            if f.endswith(("thresholds.csv", "lr_steps.csv")) or "scores" in os.path.basename(f):
                continue
            try:
                if ",final_test," in open(f).read():
                    print(os.path.relpath(d, "v2/bateria")); break
            except OSError:
                pass
EOF
echo "   $(grep -c 'run_' "${LISTA}") execucoes"
rsync "${OPTS[@]}" -r --files-from="${LISTA}" --exclude='.lock' \
  v2/bateria/ "${GPPD}:${REMOTO}/new_results/sdumont/"

echo "== diagnosticos de HPC (perfil, ligacao entre GPUs, testes A/B e de rede)"
if [[ -d v2/results/perfil_ddp ]]; then
  rsync "${OPTS[@]}" --exclude='*.sqlite' v2/results/perfil_ddp/ "${GPPD}:${REMOTO}/new_results/sdumont/diagnosticos/perfil_ddp/"
  [[ -d v2/results/rank0 ]] && rsync "${OPTS[@]}" v2/results/rank0/ "${GPPD}:${REMOTO}/new_results/sdumont/diagnosticos/rank0/"
  [[ -d v2/results/mitiga ]] && rsync "${OPTS[@]}" v2/results/mitiga/ "${GPPD}:${REMOTO}/new_results/sdumont/diagnosticos/mitigacao/"
  # padroes que ainda nao existem (ex.: teste de rede) nao podem derrubar o envio (set -e + pipefail)
  { ls logs/diag_link_*.out logs/diag_link_completo_*.log logs/perfil_ddp_*.out logs/perfil_anl_*.out \
       logs/perfil_thr_*.out logs/ab_telemetria_*.out logs/rank0_*.out logs/diag_rede_*.out logs/diag_rede_completo_* logs/mitiga_*.out 2> /dev/null || true; } \
    | sed 's#^logs/##' > "${LISTA}"
  if [[ -s "${LISTA}" ]]; then
    rsync "${OPTS[@]}" --files-from="${LISTA}" logs/ "${GPPD}:${REMOTO}/new_results/sdumont/diagnosticos/logs/"
  fi
fi

echo "== queda do clock da Grace nos GH200 (nvidia-powerd; ACHADOS.md secoes 15-17)"
[[ -d v2/results/gh200_host ]] && rsync "${OPTS[@]}" --exclude='*.sqlite' --exclude='*.nsys-rep' \
  v2/results/gh200_host/ "${GPPD}:${REMOTO}/new_results/sdumont/diagnosticos/gh200_host/"
echo "== relatorio da queda do clock -> ~/mestrado/relatorio_clock_gh200/"
[[ -d v2/relatorio_clock_gh200 ]] && rsync "${OPTS[@]}" --exclude='*.aux' --exclude='*.fdb_latexmk' --exclude='*.fls' \
  --exclude='*.log' v2/relatorio_clock_gh200/ "${GPPD}:mestrado/relatorio_clock_gh200/"

echo "== explicabilidade (pesos, mapas, analise e execucoes de treino)"
if [[ -d v2/xai/saida ]]; then
  for d in saida pesos treino; do
    [[ -d "v2/xai/${d}" ]] && rsync "${OPTS[@]}" "v2/xai/${d}/" "${GPPD}:${REMOTO}/new_results/sdumont/explicabilidade/${d}/"
  done
  rsync "${OPTS[@]}" v2/xai/README.md "${GPPD}:${REMOTO}/new_results/sdumont/explicabilidade/README.md"
fi
echo "== generalizacao entre bases (HCPA <-> DDR/EyePACS)"
if [[ -d v2/cruzado/saida ]]; then
  for d in saida pesos treino; do
    [[ -d "v2/cruzado/${d}" ]] && rsync "${OPTS[@]}" "v2/cruzado/${d}/" "${GPPD}:${REMOTO}/new_results/sdumont/generalizacao_entre_bases/${d}/"
  done
fi
echo "== testes anteriores a bateria (smoke, varredura da taxa de aprendizado, piloto)"
for d in hybrid hybrid_opt pytorch_base pytorch_opt retfound_green tensorflow_base tensorflow_opt _probes; do
  [[ -d "v2/results/${d}" ]] && rsync "${OPTS[@]}" "v2/results/${d}/" "${GPPD}:${REMOTO}/new_results/sdumont/testes_pre_bateria/${d}/"
done
[[ -f v2/results/resumo_testes_gh200_hcpa.csv ]] && rsync "${OPTS[@]}" v2/results/resumo_testes_gh200_hcpa.csv "${GPPD}:${REMOTO}/new_results/sdumont/testes_pre_bateria/"
[[ -d v2/testes_pre_bateria ]] && rsync "${OPTS[@]}" v2/testes_pre_bateria/ "${GPPD}:${REMOTO}/new_results/sdumont/testes_pre_bateria/piloto/"
echo "== artigo PDP 2027: scripts e dados das figuras e analises"
if [[ -d v2/artigo_pdp2027 ]]; then
  ( cd v2/artigo_pdp2027 && ls make_fig*_v2.py make_figures_v2.py analises_revisao4.py analises_revisao4_saida.txt \
      pdp_dados.json profile_timeline.json 2> /dev/null ) > "${LISTA}" || true
  [[ -s "${LISTA}" ]] && rsync "${OPTS[@]}" --files-from="${LISTA}" v2/artigo_pdp2027/ "${GPPD}:${REMOTO}/new_results/sdumont/artigo_pdp2027/"
fi
echo "== logs de todos os jobs"
rsync "${OPTS[@]}" --include='*.out' --include='*.err' --include='*.log' --include='*.txt' --exclude='*' logs/ "${GPPD}:${REMOTO}/new_results/sdumont/logs_jobs/"
echo "== analise e MANIFEST"
[[ -d v2/analise/saida ]] && rsync "${OPTS[@]}" v2/analise/saida/ "${GPPD}:${REMOTO}/new_results/sdumont/analise/"
rsync "${OPTS[@]}" v2/tools/MANIFEST_gppd.md "${GPPD}:${REMOTO}/new_results/sdumont/MANIFEST.md"
echo "== pronto"
