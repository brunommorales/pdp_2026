#!/usr/bin/env python3
"""Alimentador da bateria v2 no SDumont.

Baterias (por numero de GPUs), cada uma com 2 arquiteturas x 2 datasets x 7 abordagens:
    B1_1gpu -> B2_4gpu -> B3_8gpu            campanha principal (padrao)
    B4_2gpu -> B5_6gpu                       escalas intermediarias (2 GPUs num no; 6 = 2 nos x 3)
B4/B5 so entram com BATERIA_ATE=B4|B5 explicito (v2/run_b4.sh, v2/run_b5.sh). Sem a
variavel, tudo aqui (status, submeter, concluida) enxerga so B1..B3: o vigia antigo, os
alimentadores run_b2/run_b3 e as agendas que esperam `concluida` nao mudam de comportamento.
B4 e B5 rodam JUNTAS (BATERIA_ATE=B5): cada job da B5 usa 6 das 8 GPUs da cota e a B4 preenche
as outras 2 (um bloco por vez enquanto a B5 ainda precisar de vagas); ver RECHEIO abaixo.
B4/B5 so sao submetidas com o codigo identico ao da B1 (codigo_referencia.sha256).
Cada CELULA (bateria x arquitetura x dataset x abordagem) = UM job com as 10 execucoes
juntas (run_0..run_9, sementes de v2/baterias/sementes.txt, iguais em todas as celulas).

Lancamento gradual: por arquitetura (cada fila tem cota propria de 8 GPUs por usuario),
mantem no maximo CAP_GPUS (run + pend) de jobs da bateria; a bateria k+1 so entra quando
todas as celulas da k ja foram submetidas; dentro de uma bateria, as celulas mais longas
primeiro (menor prazo total). Celula que saiu da fila incompleta e relancada (o job pula
execucoes ja concluidas); sem progresso em 3 tentativas -> marcada FALHA.

    python3 v2/baterias/bateria.py plano          # estimativas e ordem
    python3 v2/baterias/bateria.py status         # o que esta pronto / na fila / falhou
    python3 v2/baterias/bateria.py submeter [--dry]
    python3 v2/baterias/bateria.py reabrir B2     # tira a marca FALHA dos blocos da B2
BATERIA_ATE=B2 limita plano/status/submeter/concluida a B1..B2 (usado por v2/run_b2.sh);
BATERIA_ATE=B5 inclui B1..B5 (B5 com a B4 de recheio).
Varios alimentadores podem rodar ao mesmo tempo (vigia, run_b2, run_b3, em logins
diferentes): o ciclo de submissao roda sob uma trava (diretorio criado com mkdir, atomico
no sistema de arquivos compartilhado), entao nenhuma celula e submetida duas vezes.
Resultados: v2/bateria/<B>/<abordagem>/<gpu>_<N>gpu_<dataset>/run_<k>/
"""
import contextlib
import glob
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.dirname(V2)
ESTADO = os.path.join(V2, "baterias", "estado.json")
SEEDS = os.path.join(V2, "baterias", "sementes.txt")
RUNS = 10
CAP_GPUS = int(os.environ.get("CAP_GPUS", "16"))   # run+pend por fila (cota = 8)
MAX_TENT = 3
# Limite da ASSOCIACAO do usuario: 24 h por job (sacctmgr assoc MaxWall=1-00:00:00), apesar
# de a particao e a QOS nao terem limite e de o `sbatch --test-only` aceitar 6 dias: o job
# so fica preso com AssocMaxWallDurationPerJobLimit. Celula que nao cabe em 24 h vira BLOCOS
# de execucoes consecutivas (run_0-2, run_3-5, ...), submetidos JUNTOS.
MAXWALL_MIN = 24 * 60
SEGURANCA = 1.3     # folga sobre a estimativa ao dimensionar o bloco

BATERIAS = [("B1_1gpu", 1), ("B2_4gpu", 4), ("B3_8gpu", 8), ("B4_2gpu", 2), ("B5_6gpu", 6)]
N_PADRAO = 3        # sem BATERIA_ATE: so B1..B3 (B4/B5 preparadas em 14/11/2026, lancamento manual)
GPUS_POR_PREFIXO = {b[:2]: n for b, n in BATERIAS}    # "B3" -> 8 (nome do job: h2b_B3_...)
# B4 + B5 juntas (pedido do usuario em 14/11/2026: terminar tudo o mais rapido possivel). A cota
# e de 8 GPUs por fila: um job da B5 (6 GPUs) deixa 2 livres e a B4 (2 GPUs) PREENCHE essas 2.
# Enquanto a B5 ainda precisar de vagas (bloco nao submetido ou pendente), a B4 fica com no
# maximo UM bloco em voo: assim a B5 sempre acha 6 GPUs da cota quando a anterior termina, e
# nunca fica esperando a B4 liberar. Depois disso (ou com BATERIA_ATE=B4) a B4 segue as regras
# normais. A ordem de submissao poe a B5 antes da B4.
ORDEM_SUBMISSAO = ["B1_1gpu", "B2_4gpu", "B3_8gpu", "B5_6gpu", "B4_2gpu"]
RECHEIO, PRINCIPAL = "B4_2gpu", "B5_6gpu"
MOTOR_EXIGIDO = ("B4_2gpu", "B5_6gpu")     # so submetem com o codigo identico ao da B1
ARCHS = {"gh200": ("ict-gh200", "nvidia-gh200-120gb"),
         "h100": ("ict-h100", "nvidia-h100-80gb-hbm3")}
DATASETS = ["ddr_eyepacs", "all-tfrec-v2"]
DS_CURTO = {"ddr_eyepacs": "ddr", "all-tfrec-v2": "hcpa"}
APPS = ["tensorflow_base", "pytorch_base", "hybrid", "retfound_green", "tensorflow_opt",
        "pytorch_opt", "hybrid_opt"]
# minutos por execucao, 1 GPU, HCPA, GH200 (testes de 10/11/2026, run_elapsed_s).
# CNNs = InceptionV3: estimativa conservadora a partir da vazao (a EfficientNetV2-S medida
# era 1,4-2,5x mais lenta); o walltime ainda leva x1,5 + 1 h de folga.
T1 = {"hybrid": 43.5, "tensorflow_base": 45.0, "retfound_green": 34.0, "pytorch_base": 30.0,
      "tensorflow_opt": 25.0, "hybrid_opt": 19.9, "pytorch_opt": 15.0}
DS_FATOR = {"all-tfrec-v2": 1.0, "ddr_eyepacs": 6.5}          # DDR: 6,5x imagens/epoca
EFIC = {(4, "all-tfrec-v2"): 0.75, (8, "all-tfrec-v2"): 0.55,  # eficiencia de escala assumida
        (4, "ddr_eyepacs"): 0.85, (8, "ddr_eyepacs"): 0.75,    # (6 GPUs HCPA medido: 0,57-0,88)
        # B4/B5: conservador (so dimensiona walltime e ordem). Na GH200 as versoes compiladas
        # quase nao aceleram com 2 GPUs (hybrid_opt 0,97x; v2/results/perfil_ddp/ACHADOS_PERFIL.txt)
        (2, "all-tfrec-v2"): 0.60, (2, "ddr_eyepacs"): 0.70,
        (6, "all-tfrec-v2"): 0.55, (6, "ddr_eyepacs"): 0.70}


def est_run_min(app, ds, n):
    t = T1[app] * DS_FATOR[ds]
    return t if n == 1 else t / (n * EFIC[(n, ds)]) + 3.0


def _walltime(minutos):
    h = math.ceil(minutos / 60)
    return f"{h // 24}-{h % 24:02d}:00:00"


def baterias_ativas():
    """BATERIAS ate BATERIA_ATE (B1..B5 ou o nome completo); sem a variavel, so B1..B3."""
    alvo = os.environ.get("BATERIA_ATE", "").strip()
    if not alvo:
        return BATERIAS[:N_PADRAO]
    for i, (b, _) in enumerate(BATERIAS):
        if alvo in (b, b.split("_")[0]):
            return BATERIAS[:i + 1]
    raise SystemExit(f"[bateria] BATERIA_ATE desconhecida: {alvo!r} (use B1, B2, B3, B4 ou B5)")


TRAVA = os.path.join(V2, "baterias", ".trava_submeter")
TRAVA_VELHA_S = 1800      # dono morto sem soltar (SIGKILL, queda do login) -> trava velha


@contextlib.contextmanager
def trava():
    """Exclusao mutua entre alimentadores, inclusive em logins diferentes (mkdir e atomico)."""
    host, t0 = socket.gethostname(), time.time()
    while True:
        try:
            os.mkdir(TRAVA)
            break
        except FileExistsError:
            pass
        try:
            idade = time.time() - os.stat(TRAVA).st_mtime
        except OSError:
            continue                       # acabou de ser solta
        try:
            dono = open(os.path.join(TRAVA, "dono")).read().split()
        except OSError:
            dono = []
        velha = idade > TRAVA_VELHA_S
        if len(dono) >= 2 and dono[0] == host and dono[1].isdigit():
            try:
                os.kill(int(dono[1]), 0)
            except ProcessLookupError:
                velha = True               # mesmo login e o processo dono nao existe mais
            except PermissionError:
                pass
        if velha:
            print(f"[bateria] removendo trava velha (dono={' '.join(dono) or '?'}, {idade:.0f} s)")
            shutil.rmtree(TRAVA, ignore_errors=True)
            continue
        if time.time() - t0 > TRAVA_VELHA_S + 120:
            raise SystemExit("[bateria] trava ocupada ha mais de 30 min; ciclo abortado")
        time.sleep(5)
    with open(os.path.join(TRAVA, "dono"), "w") as f:
        f.write(f"{host} {os.getpid()} {time.strftime('%F_%T')}\n")
    # SIGTERM vira SystemExit para o finally soltar a trava
    antigo = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        yield
    finally:
        shutil.rmtree(TRAVA, ignore_errors=True)
        signal.signal(signal.SIGTERM, antigo)


def celulas():
    """Ordem de submissao por arquitetura: bateria (ORDEM_SUBMISSAO), depois mais longa primeiro."""
    out = []
    for b, n in sorted(baterias_ativas(), key=lambda x: ORDEM_SUBMISSAO.index(x[0])):
        for arch in ARCHS:
            cel = [dict(bat=b, n=n, arch=arch, ds=ds, app=app) for ds in DATASETS for app in APPS]
            cel.sort(key=lambda c: -est_run_min(c["app"], c["ds"], n))
            out += cel
    for c in out:
        c["nome"] = f"h2b_{c['bat'][:2]}_{c['arch']}_{DS_CURTO[c['ds']]}_{c['app']}"
        c["chave"] = f"{c['bat']}/{c['arch']}/{c['ds']}/{c['app']}"
        c["dir"] = os.path.join(V2, "bateria", c["bat"], c["app"],
                                f"{ARCHS[c['arch']][1]}_{c['n']}gpu_{c['ds']}")
        er = est_run_min(c["app"], c["ds"], c["n"])
        c["est_run"] = er
        c["est_job_min"] = RUNS * er + 10
        k = max(1, min(RUNS, int((MAXWALL_MIN - 60) // (SEGURANCA * er))))
        blocos = []
        for r0 in range(0, RUNS, k):
            r1 = min(RUNS, r0 + k) - 1
            nome = c["nome"] if k >= RUNS else f"{c['nome']}_r{r0}-{r1}"
            blocos.append(dict(r0=r0, r1=r1, nome=nome, chave=f"{c['chave']}/r{r0}-{r1}",
                               wall=_walltime(min(MAXWALL_MIN, (r1 - r0 + 1) * er * 1.5 + 60))))
        c["blocos"] = blocos
    return out


def feitos(c, r0=0, r1=RUNS - 1):
    n = 0
    for d in glob.glob(os.path.join(c["dir"], "run_*")):
        try:
            k = int(os.path.basename(d).split("_")[1])
        except (IndexError, ValueError):
            continue
        if not r0 <= k <= r1:
            continue
        for f in glob.glob(os.path.join(d, "*.csv")):
            if f.endswith(("thresholds.csv", "lr_steps.csv")) or "scores" in os.path.basename(f):
                continue
            try:
                if ",final_test," in open(f).read():
                    n += 1
                    break
            except OSError:
                pass
    return n


def fila():
    """{nome_do_job: (jobid, estado, particao)} dos MEUS jobs.

    Se o squeue falhar (timeout do slurmctld e comum), ABORTA o ciclo: devolver {} faria
    todo bloco em execucao parecer "fora da fila" e ser ressubmetido em duplicata.
    """
    user = os.environ.get("USER", "")
    if not user:
        raise SystemExit("[bateria] USER vazio; ciclo abortado")
    r = subprocess.run(["squeue", "-u", user, "-h", "-o", "%j|%i|%t|%P"], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[bateria] squeue falhou ({r.returncode}): {r.stderr.strip()[:200]}; ciclo abortado")
    out = {}
    for ln in r.stdout.splitlines():
        j, i, t, p = ln.split("|")
        out[j] = (i, t, p)
    return out


def carrega():
    try:
        return json.load(open(ESTADO))
    except (OSError, ValueError):
        return {}


def salva(st):
    tmp = ESTADO + ".tmp"
    json.dump(st, open(tmp, "w"), indent=1, sort_keys=True)
    os.replace(tmp, ESTADO)


def cmd_plano():
    tot = {}
    print(f"{'bateria':8s} {'arch':6s} {'dataset':13s} {'abordagem':16s} {'min/exec':>8s} {'h/celula':>8s} {'GPU-h':>7s}")
    for c in celulas():
        m = est_run_min(c["app"], c["ds"], c["n"])
        gh = c["n"] * c["est_job_min"] / 60
        tot.setdefault((c["bat"], c["arch"]), 0.0)
        tot[(c["bat"], c["arch"])] += gh
        print(f"{c['bat']:8s} {c['arch']:6s} {c['ds']:13s} {c['app']:16s} {m:8.1f} {c['est_job_min'] / 60:8.1f} {gh:7.0f}")
    print("\nGPU-h por bateria e arquitetura (prazo ideal = GPU-h / GPUs usaveis da cota de 8;"
          " com 6 GPUs por job so cabe 1 job, 6 GPUs):")
    for arch in ARCHS:
        s = d = 0
        for b, n in baterias_ativas():
            g = tot[(b, arch)]
            s += g
            d += g / ((8 // n) * n) / 24
            print(f"  {arch:6s} {b}: {g:6.0f} GPU-h  ~{g / ((8 // n) * n) / 24:4.1f} dias")
        print(f"  {arch:6s} TOTAL: {s:6.0f} GPU-h  ~{d:4.1f} dias (com a fila 100% ocupada)")


def cmd_status():
    q = fila()
    st = carrega()
    resumo = {}
    for c in celulas():
        k = (c["bat"], c["arch"])
        f = feitos(c)
        estados = []
        for b in c["blocos"]:
            if b["nome"] in q:
                estados.append(f"r{b['r0']}-{b['r1']}:{q[b['nome']][1]}")
            elif st.get(b["chave"], {}).get("falha"):
                estados.append(f"r{b['r0']}-{b['r1']}:FALHA")
        est = "PRONTA" if f >= RUNS else (" ".join(estados) if estados else ("incompleta" if f else "-"))
        resumo.setdefault(k, []).append((c, f, est))
    for (b, arch), lst in resumo.items():
        prontas = sum(1 for _, f, _ in lst if f >= RUNS)
        print(f"\n== {b} {arch}: {prontas}/{len(lst)} celulas prontas, "
              f"{sum(f for _, f, _ in lst)}/{len(lst) * RUNS} execucoes")
        for c, f, est in lst:
            if est != "-" or f:
                print(f"   {c['ds']:13s} {c['app']:16s} {f:2d}/{RUNS}  {est}")


# Ambiente do job FIXADO aqui: com --export=ALL, variaveis do shell em que o vigia foi
# iniciado (HCPA_*, SD_*, OMP_NUM_THREADS, DEV, ...) vazariam para os jobs sem registro.
AMBIENTE_JOB = dict(HCPA_WEIGHTS_OUT="", HCPA_GPU_SAMPLE_MS="", HCPA_IDLE_SECONDS="10", HCPA_LOG_LR_STEPS="1",
                    HCPA_TF_XLA_FLAGS="", HCPA_V2_CC_DIR="", OMP_NUM_THREADS="8", NCCL_DEBUG="WARN",
                    DEV="0", EXCLUSIVE="", CPUS_PER_GPU="12", TAG_SUFFIX="", EXTRA_ARGS="", LR_SCALE="sqrt",
                    EPOCHS="200", BASE_SEED="42")


def submeter(c, b, dry):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HCPA_", "SD_"))}
    env.update(AMBIENTE_JOB, DATASET=c["ds"], RUN_START=str(b["r0"]), RUN_END=str(b["r1"]),
               SEEDS_FILE=SEEDS, RESULTS_ROOT=f"bateria/{c['bat']}", JOB_NAME=b["nome"],
               TIME=b["wall"], SUBMIT="0" if dry else "1")
    r = subprocess.run([os.path.join(V2, "submit_v2.sh"), c["arch"], str(c["n"]), c["app"]],
                       capture_output=True, text=True, env=env, cwd=PROJECT)
    out = (r.stdout + r.stderr).strip()
    m = re.search(r"job (\d+)", r.stdout)       # so o stdout: avisos do sbatch vao para o stderr
    jid = m.group(1) if m else None
    return r.returncode == 0 and (dry or jid is not None), jid, out


def cmd_submeter(dry=False):
    with trava():
        _submeter(dry)


def cmd_reabrir():
    """Tira a marca FALHA (e zera as tentativas sem progresso) dos blocos de UMA bateria."""
    alvo = sys.argv[2] if len(sys.argv) > 2 else ""
    nomes = [b for b, _ in BATERIAS if alvo in (b, b.split("_")[0])]
    if not nomes:
        raise SystemExit("uso: bateria.py reabrir B1|B2|B3|B4|B5")
    with trava():
        st = carrega()
        n = 0
        for chave, e in st.items():
            if chave.startswith(nomes[0] + "/") and e.get("falha"):
                e.pop("falha")
                e["sem_progresso"] = 0
                n += 1
                print(f"reaberto: {chave}")
        salva(st)
    print(f"{n} bloco(s) reaberto(s) em {nomes[0]}; o proximo ciclo do alimentador os relanca.")


def motor_igual_b1():
    """Codigo do experimento (motor, receitas, run_v2.srm, sementes) identico ao da B1?"""
    import hashlib
    try:
        for ln in open(os.path.join(V2, "baterias", "codigo_referencia.sha256")):
            if ln.strip():
                h, rel = ln.split()
                if hashlib.sha256(open(os.path.join(PROJECT, rel), "rb").read()).hexdigest() != h:
                    return False
    except (OSError, ValueError):
        return False
    return True


def _precisa_vaga(cs, q, st):
    """Algum bloco destas celulas ainda vai precisar de GPUs (fora da fila e incompleto, ou pendente)?"""
    for c in cs:
        for b in c["blocos"]:
            if b["nome"] in q:
                if q[b["nome"]][1] == "PD":
                    return True
            elif feitos(c, b["r0"], b["r1"]) < b["r1"] - b["r0"] + 1 and not st.get(b["chave"], {}).get("falha"):
                return True
    return False


def _submeter(dry):
    q = fila()
    st = carrega()
    agora = time.strftime("%F %T")
    motor_ok = None
    retidas = []
    for arch, (part, _) in ARCHS.items():
        inflight = 0
        for nome, (_, _, p) in q.items():
            if nome.startswith("h2b_") and p == part:
                inflight += GPUS_POR_PREFIXO.get(nome[4:6], 1)
        cels = [c for c in celulas() if c["arch"] == arch]
        # B4 de recheio enquanto a B5 (ativa) ainda precisar de vagas nesta fila
        recheio_ativo = _precisa_vaga([c for c in cels if c["bat"] == PRINCIPAL], q, st)
        voo_recheio = sum(GPUS_POR_PREFIXO[RECHEIO[:2]] for nome, (_, _, p) in q.items()
                          if nome.startswith(f"h2b_{RECHEIO[:2]}_") and p == part)
        bloqueada = None          # bateria a partir da qual ainda nao pode submeter
        for c in cels:
            recheio = recheio_ativo and c["bat"] == RECHEIO
            if bloqueada and c["bat"] != bloqueada and not (recheio and bloqueada == PRINCIPAL):
                break
            pend = []
            for b in c["blocos"]:
                if b["nome"] in q:
                    continue
                f = feitos(c, b["r0"], b["r1"])
                e = st.setdefault(b["chave"], {})
                if f >= b["r1"] - b["r0"] + 1 or e.get("falha"):
                    continue
                # bloco incompleto fora da fila: avalia o ULTIMO job uma unica vez
                if e.get("jobs") and e.get("avaliado") != e["jobs"][-1]:
                    e["avaliado"] = e["jobs"][-1]
                    e["sem_progresso"] = (e.get("sem_progresso", 0) + 1
                                          if f <= e.get("feitos_ao_submeter", -1) else 0)
                    if e["sem_progresso"] >= MAX_TENT:
                        e["falha"] = agora
                        print(f"[{agora}] FALHA {b['chave']} ({f} prontos) apos {MAX_TENT} jobs sem progresso")
                        continue
                pend.append((b, f, e))
            if not pend:
                continue
            if c["bat"] in MOTOR_EXIGIDO:
                if motor_ok is None:
                    motor_ok = motor_igual_b1()
                if not motor_ok:
                    retidas.append(c["chave"])
                    continue
            if recheio:
                # preenche as 2 GPUs que a B5 deixa livres: um bloco por vez
                if voo_recheio > 0 or (inflight > 0 and inflight + c["n"] > CAP_GPUS):
                    continue
                pend = pend[:1]
            # fora do recheio, todos os blocos pendentes da celula vao JUNTOS (as 10 execucoes juntas)
            elif inflight > 0 and inflight + len(pend) * c["n"] > CAP_GPUS:
                bloqueada = c["bat"]
                continue
            for b, f, e in pend:
                ok, jid, out = submeter(c, b, dry)
                msg = "simulado" if dry else (out.splitlines()[-1] if out else "")
                print(f"[{agora}] {b['chave']} wall={b['wall']} feitos={f} -> {msg}")
                if ok:
                    inflight += c["n"]
                    if recheio:
                        voo_recheio += c["n"]
                if ok and not dry:
                    e.update(tentativas=e.get("tentativas", 0) + 1, feitos_ao_submeter=f,
                             jobs=e.get("jobs", []) + [jid], ultimo=agora)
                elif not ok:
                    print(f"   ERRO: {out}")
    if retidas:
        print(f"[{agora}] {len(retidas)} celula(s) da B4/B5 RETIDAS: codigo DIFERE do da B1 (patch da XAI no "
              f"train_tf.py?). Depois do retreino TF da XAI: python3 v2/xai/patch_tf.py --reverte "
              f"(ex.: {retidas[0]})")
    if not dry:
        salva(st)


def cmd_concluida():
    """Sai com 0 quando todo bloco esta pronto ou em FALHA e nada da bateria esta na fila."""
    q = fila()
    st = carrega()
    pend = [b["chave"] for c in celulas() for b in c["blocos"]
            if b["nome"] in q or (feitos(c, b["r0"], b["r1"]) < b["r1"] - b["r0"] + 1
                                  and not st.get(b["chave"], {}).get("falha"))]
    sys.exit(0 if not pend else 1)


def cmd_motor_livre():
    """Sai com 0 quando nenhum bloco ainda vai COMECAR: todos prontos, em FALHA ou rodando com a
    copia do motor ja feita (run_v2.srm copia v2/engine para .jobtmp/<job>/engine no inicio).
    Usado por v2/xai/patch_tf.py --aplica (BATERIA_ATE=B5): dai em diante mudar o motor nao
    afeta nenhuma execucao da bateria; um bloco que precise ser RELANCADO depois disso fica
    retido pela checagem motor_igual_b1() ate o motor voltar ao original (--reverte)."""
    q = fila()
    st = carrega()
    for c in celulas():
        for b in c["blocos"]:
            if b["nome"] in q:
                jid, est, _ = q[b["nome"]]
                if est == "PD" or not os.path.exists(os.path.join(PROJECT, ".jobtmp", jid, "engine", "train_tf.py")):
                    sys.exit(1)
            elif feitos(c, b["r0"], b["r1"]) < b["r1"] - b["r0"] + 1 and not st.get(b["chave"], {}).get("falha"):
                sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"plano": cmd_plano, "status": cmd_status, "concluida": cmd_concluida, "reabrir": cmd_reabrir,
     "motor-livre": cmd_motor_livre,
     "submeter": lambda: cmd_submeter("--dry" in sys.argv)}[cmd]()
