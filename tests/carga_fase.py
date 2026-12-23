"""Prova da fase: o nvidia-powerd so percebe a GPU 0 ocupada se a checagem de 2 s da thread de controle cair dentro (ou logo
depois) do trabalho da GPU? Dispara pulsos isolados de HCPA_PULSO_MS ms (kernel de espera) na GPU 0, cada um posicionado
para que a proxima checagem em repouso aconteca HCPA_OFFSETS segundos depois do inicio do pulso (negativo = checagem antes
do pulso). Le /proc/<pid>/task/<tid>/schedstat do daemon (o container ve o /proc do host) a cada ~1 ms.
  HCPA_PID, HCPA_TID   processo do nvidia-powerd e a sua thread de controle
  HCPA_OFFSETS         lista separada por virgulas (s); HCPA_REPET repeticoes de cada (ordem embaralhada, semente fixa)
  HCPA_SAIDA           arquivo .jsonl, uma linha por tentativa
Uma tentativa "engatou" se a thread de controle passou ao laco de 50 ms (>= 3 execucoes em 0,4 s ou uma execucao > 0,1 ms)
logo depois da checagem prevista. Entre tentativas espera o daemon voltar ao repouso (duas execucoes ~2 s separadas).
Tambem grava a utilizacao da GPU 0 segundo o NVML (so as mudancas) em volta de cada pulso.
"""
import json
import os
import random
import time

import pynvml as nv
import torch

pid, tid = os.environ["HCPA_PID"], os.environ["HCPA_TID"]
offs = [float(x) for x in os.environ.get("HCPA_OFFSETS", "0.05").split(",")]
repet = int(os.environ.get("HCPA_REPET", "2"))
pulso_ms = float(os.environ.get("HCPA_PULSO_MS", "100"))
saida = os.environ["HCPA_SAIDA"]
fd = os.open(f"/proc/{pid}/task/{tid}/schedstat", os.O_RDONLY)
nv.nvmlInit()
hg = nv.nvmlDeviceGetHandleByIndex(0)


def le():
    run, _, n = map(int, os.pread(fd, 64, 0).split())
    return run, n


ult = le()
evs = []          # (t, ns de CPU desde a leitura anterior) a cada nova execucao da thread de controle


def amostra():
    global ult
    r = le()
    if r[1] != ult[1]:
        evs.append((time.time(), r[0] - ult[0]))
    ult = r


def ate(t_fim, util=None, passo=0.001):
    while time.time() < t_fim:
        amostra()
        if util is not None:
            u = nv.nvmlDeviceGetUtilizationRates(hg).gpu
            if not util or util[-1][1] != u:
                util.append((time.time(), u))
        time.sleep(passo)


def repouso(limite=30.0):
    """espera duas execucoes seguidas separadas por ~2 s e devolve (instante da ultima, intervalo)"""
    t0 = time.time()
    n0 = len(evs)
    while time.time() - t0 < limite:
        ate(time.time() + 0.05)
        novos = evs[n0:]
        if len(novos) >= 2:
            (a, _), (b, nsb) = novos[-2], novos[-1]
            if 1.95 <= b - a <= 2.05 and nsb < 100_000 and time.time() - b < 1.5:
                return b, b - a
    return None, None


dev = torch.device("cuda", 0)
x = torch.zeros(1 << 20, device=dev)
torch.cuda._sleep(1000)
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
for _ in range(3):
    e0.record(); torch.cuda._sleep(100_000_000); e1.record(); torch.cuda.synchronize()
ciclos_ms = 100_000_000 / e0.elapsed_time(e1)
print(f"[fase] calibracao {ciclos_ms / 1e3:.0f} MHz; offsets {offs} x {repet}", flush=True)
plano = [o for o in offs for _ in range(repet)]
random.Random(7).shuffle(plano)
with open(saida, "a", buffering=1) as f:
    for k, o in enumerate(plano):
        tb, per = repouso()
        if tb is None:
            print(f"[fase] {k}: daemon nao voltou ao repouso; pulando", flush=True)
            continue
        T = tb + per
        s = T - o
        while s - time.time() < 0.05:
            T += per
            s += per
        n_ini = len(evs)
        util = []
        ate(s - 0.25)
        ate(s, util)
        fim_ev = torch.cuda.Event()
        p0 = time.time()
        torch.cuda._sleep(int(ciclos_ms * pulso_ms))
        fim_ev.record()
        while not fim_ev.query():
            amostra()
            u = nv.nvmlDeviceGetUtilizationRates(hg).gpu
            if not util or util[-1][1] != u:
                util.append((time.time(), u))
            time.sleep(0.001)
        p1 = time.time()
        ate(max(T, p1) + 0.6, util)
        janela = [(t - T, ns) for t, ns in evs[n_ini:] if t >= T - 0.02]
        perto = [(dt, ns) for dt, ns in janela if dt <= 0.45]
        engatou = len(perto) >= 3 or any(ns > 100_000 for _, ns in perto)
        u_T = [u for t, u in util if t <= T + 0.005][-1:] or [None]
        lin = dict(k=k, offset=o, T=T, intervalo=round(per, 4), pulso_ini=p0, pulso_fim=p1, pulso_ms=round((p1 - p0) * 1000, 1),
                   engatou=engatou, util_em_T=u_T[0], util=[(round(t - T, 4), u) for t, u in util],
                   execucoes=[(round(dt, 4), ns) for dt, ns in janela])
        f.write(json.dumps(lin) + "\n")
        print(f"[fase] {k:2d} offset {o:+.3f} s  pulso {lin['pulso_ms']:.0f} ms  util na checagem {u_T[0]}  "
              f"-> {'ENGATOU' if engatou else 'nao'}", flush=True)
print("[fase] fim", flush=True)
