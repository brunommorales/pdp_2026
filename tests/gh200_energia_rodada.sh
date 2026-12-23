#!/usr/bin/env bash
# Uma rodada de condicoes do experimento do clock da Grace (chamada por gh200_energia.srm dentro de um passo srun).
#   gh200_energia_rodada.sh <rotulo> <pasta de saida> <com treino: 0|1>
# Em cada condicao: a sonda de ciclos (v2/tests/ciclos.py) mede 18 s no ultimo nucleo do modulo da GPU 0; a carga
# comeca 4 s depois do inicio da sonda e dura 10 s (ve-se a queda comecar e terminar). O amostrador
# (v2/tests/amostra_energia.py) registra potencia, clock da GPU e temperatura durante a rodada inteira.
set -u
ROT="$1"; OUT="$2"; TREINO="${3:-0}"
expande() { python3 -c "import sys; s=set()
for p in sys.argv[1].split(','):
    a,_,b=p.partition('-'); s.update(range(int(a), int(b or a)+1))
print(' '.join(map(str, sorted(s))))" "$1"; }
agenda() { python3 -c "import time; print(f'{time.time() + $1:.3f}')"; }
dorme_ate() { python3 -c "import time; time.sleep(max(0.0, $1 - time.time()))"; }
soma() { python3 -c "print(f'{$1 + $2:.3f}')"; }
no_da_gpu() { local b; b="$(nvidia-smi -i "$1" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f')"; cat "/sys/bus/pci/devices/${b: -12}/numa_node"; }
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES}"
PERM=($(expande "$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"))
no0="$(no_da_gpu "${G[0]}")"; no1="$(no_da_gpu "${G[1]}")"
MOD0=($(expande "$(cat /sys/devices/system/node/node${no0}/cpulist)"))
MOD1=($(expande "$(cat /sys/devices/system/node/node${no1}/cpulist)"))
NUC="${MOD0[-1]}"                                  # sonda
CARGA="${MOD0[0]}-${MOD0[3]}"                      # processo que alimenta a GPU 0 (mesmo modulo, como no treino)
CHEIA=("${MOD0[@]:4:${#MOD0[@]}-5}")              # demais nucleos do modulo da GPU 0 (CPU cheia)
AMOS="${PERM[-1]}"                                 # amostrador, no ultimo modulo
TRE="${MOD0[0]}-${MOD0[11]},${MOD1[0]}-${MOD1[11]}"
P="/v2/${OUT#v2/}"
cpuinfo() { for k in "$@"; do d=/sys/devices/system/cpu/cpu$k/cpufreq
  echo "   cpu$k gov=$(cat $d/scaling_governor) min=$(cat $d/scaling_min_freq) max=$(cat $d/scaling_max_freq) setspeed=$(cat $d/scaling_setspeed 2>/dev/null)"; done; }
{
  echo "== rodada ${ROT}  $(hostname) job ${SLURM_JOB_ID} passo ${SLURM_STEP_ID}  GPUs ${CUDA_VISIBLE_DEVICES}  $(date '+%F %T')"
  echo "   GPU ${G[0]} no no ${no0}, GPU ${G[1]} no no ${no1}; sonda ${NUC}; carga ${CARGA}; CPU cheia ${#CHEIA[@]} nucleos; amostrador ${AMOS}"
  cpuinfo "${NUC}" "${MOD0[0]}" "${AMOS}"
  echo "   governadores no no: $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c | tr '\n' ' ')"
  nvidia-smi -q -d POWER -i "${G[0]}" | grep -A6 "Module Power Readings"
} | tee "${OUT}/${ROT}_cabecalho.txt"

rm -f "${OUT}/${ROT}_pare"
taskset -c "${AMOS}" v2/tools/incontainer.sh pt bash -c "cd /v2 && env HCPA_SAIDA=${P} HCPA_NOME=${ROT} \
    HCPA_SOQUETE=${no0} HCPA_SOQUETE_OUTRO=${no1} HCPA_PARE=${P}/${ROT}_pare python3 /v2/tests/amostra_energia.py" \
    > "${OUT}/${ROT}_amostrador.log" 2>&1 &
PA=$!
sleep 10

cond() {   # nome tipo(gpu0|gpu1|cpu|gpu0_cpu|nada) modo
  local nome="$1" tipo="$2" modo="$3" ini pids=() gi=0
  ini="$(agenda 25)"
  echo "=== ${nome} $(date +%T)"
  if [[ "${tipo}" == gpu* ]]; then
    [ "${tipo}" = gpu1 ] && gi=1
    ( taskset -c "${CARGA}" v2/tools/incontainer.sh pt bash -c "cd /v2 && env CUDA_VISIBLE_DEVICES=${G[$gi]} \
        HCPA_MODO=${modo} HCPA_SEG=10 HCPA_INICIO=${ini} python3 /v2/tests/carga_modos.py" \
        > "${OUT}/${ROT}_${nome}.log" 2>&1 ) & pids+=($!)
  fi
  if [[ "${tipo}" == cpu || "${tipo}" == gpu0_cpu ]]; then
    ( dorme_ate "${ini}"
      for c in "${CHEIA[@]}"; do taskset -c "${c}" timeout 10 python3 -c "
x = 0
while True:
    x = (x * 1103515245 + 12345) % 2147483648" & done; wait ) & pids+=($!)
  fi
  if [ "${tipo}" = gpu0 ] && [ "${modo}" = matmul ]; then
    ( dorme_ate "$(soma "${ini}" 5)"; nvidia-smi -q -d POWER,PERFORMANCE -i "${G[0]}" > "${OUT}/${ROT}_${nome}_smi.txt" 2>&1 ) & pids+=($!)
  fi
  dorme_ate "$(soma "${ini}" -4)"
  HCPA_NUCLEO="${NUC}" HCPA_SEG=18 HCPA_NOME="${ROT}_${nome}" HCPA_SAIDA="${OUT}" python3 v2/tests/ciclos.py
  (( ${#pids[@]} )) && wait "${pids[@]}" 2>/dev/null   # sem a lista vazia: "wait" sozinho esperaria o amostrador
  grep -hE "\[carga\]|Error|Traceback" "${OUT}/${ROT}_${nome}.log" 2>/dev/null | head -3
  echo "{\"nome\": \"${nome}\", \"tipo\": \"${tipo}\", \"modo\": \"${modo}\", \"inicio\": ${ini}, \"seg\": 10}" >> "${OUT}/${ROT}_condicoes.jsonl"
  sleep 5
}

cond parada nada -
cond espera gpu0 espera
cond duty25 gpu0 duty25
cond duty50 gpu0 duty50
cond matmul gpu0 matmul
cond copia gpu0 copia
cond cpu_cheia cpu -
cond cpu_cheia_matmul gpu0_cpu matmul
cond outro_matmul gpu1 matmul
cond parada_fim nada -

if [ "${TREINO}" = 1 ]; then   # treino real (CvT-13 opt., 2 GPUs, como na bateria)
  args_de() { ( source v2/approaches/_common.env; source "v2/approaches/$1.env"; printf '%q ' "${ENGINE_ARGS[@]}" ) }
  nome=treino
  echo "=== ${nome} $(date +%T)"
  ( timeout 600 taskset -c "${TRE}" v2/tools/incontainer.sh pt bash -c "cd /v2 && env CUDA_VISIBLE_DEVICES=${G[0]},${G[1]} \
      HCPA_CORRIGE=0 OMP_NUM_THREADS=8 TORCHINDUCTOR_FX_GRAPH_CACHE=1 TORCHINDUCTOR_AUTOGRAD_CACHE=1 \
      python3 -m torch.distributed.run --standalone --nproc_per_node 2 /v2/tests/corrige.py \
      --approach hybrid_opt --data_dir /data/all-tfrec-v2 --dataset all-tfrec-v2 \
      --results_dir /cc/tmp/res_${ROT} --cache_dir /cc/tmp/dados --run_id 0 --seed 1041121279 \
      --epochs 12 --lr_scale sqrt --max_steps 40 $(args_de hybrid_opt)" > "${OUT}/${ROT}_${nome}.log" 2>&1 ) & p=$!
  t=0; until grep -q "\[E003/" "${OUT}/${ROT}_${nome}.log" 2>/dev/null || (( t > 4000 )) || ! kill -0 "${p}" 2>/dev/null; do sleep 0.1; t=$((t + 1)); done
  ini="$(agenda 4)"
  ( dorme_ate "$(soma "${ini}" 5)"; nvidia-smi -q -d POWER,PERFORMANCE -i "${G[0]}" > "${OUT}/${ROT}_${nome}_smi.txt" 2>&1 ) &
  HCPA_NUCLEO="${NUC}" HCPA_SEG=14 HCPA_NOME="${ROT}_${nome}" HCPA_SAIDA="${OUT}" python3 v2/tests/ciclos.py
  echo "{\"nome\": \"${nome}\", \"tipo\": \"treino\", \"modo\": \"hybrid_opt\", \"inicio\": ${ini}, \"seg\": 10}" >> "${OUT}/${ROT}_condicoes.jsonl"
  wait "${p}"; grep -E "\[corrige\]|\[E0(0[0-9]|1[0-2])|Traceback|Error" "${OUT}/${ROT}_${nome}.log" | head -14
fi

touch "${OUT}/${ROT}_pare"; sleep 2; kill "${PA}" 2>/dev/null; wait "${PA}" 2>/dev/null
cpuinfo "${NUC}" | tee -a "${OUT}/${ROT}_cabecalho.txt"
echo "== fim da rodada ${ROT} $(date +%T)"
