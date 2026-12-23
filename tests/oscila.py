"""Laco de referencia para achar travadas periodicas do host (GH200 x H100), sem o treino.

Repete por HCPA_SEG segundos um bloco fixo de trabalho Python (~1 ms) e grava a duracao e o instante de cada bloco.
  HCPA_CUDA=0  so CPU (nenhuma chamada ao CUDA; o processo nem inicializa a GPU)
  HCPA_CUDA=1  o mesmo bloco + 20 operacoes pequenas na GPU (sem sincronizar), como os disparos do treino
Saida: JSON com a serie e um resumo (mediana, p99, blocos lentos, periodo estimado das travadas).
    python3 oscila.py   (HCPA_NOME, HCPA_SAIDA)
"""
import json
import os
import statistics as st
import sys
import time

sys.path.insert(0, "/v2/engine")
NOME = os.environ.get("HCPA_NOME", "oscila")
SAIDA = os.environ.get("HCPA_SAIDA", "/tmp")
SEG = float(os.environ.get("HCPA_SEG", "10"))
CUDA = os.environ.get("HCPA_CUDA", "0") == "1"


def main():
    numa = None
    if CUDA:
        import torch
        from common import pin_to_gpu_numa
        numa = pin_to_gpu_numa(0)
        dev = torch.device("cuda", 0)
        a = torch.ones(1, device=dev)
        b = torch.ones(1, device=dev)
        c = torch.empty(1, device=dev)
        torch.cuda.synchronize()
    else:
        cpus = os.environ.get("HCPA_CPUS")          # lista de nucleos (a mesma Grace do teste de treino)
        if cpus:
            os.sched_setaffinity(0, {int(x) for x in cpus.split(",")})

    py_t, gpu_t = [], []

    def bloco():
        t1 = time.perf_counter()
        s = 0
        for i in range(20000):
            s += i * i
        t2 = time.perf_counter()
        if CUDA:
            for _ in range(20):
                torch.add(a, b, out=c)
        t3 = time.perf_counter()
        py_t.append((t2 - t1) * 1e3)
        gpu_t.append((t3 - t2) * 1e3)
        return s

    for _ in range(200):
        bloco()
    py_t.clear()
    gpu_t.clear()
    dur, ini = [], []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < SEG:
        x = time.perf_counter()
        bloco()
        y = time.perf_counter()
        dur.append((y - x) * 1e3)
        ini.append((x - t0) * 1e3)
    if CUDA:
        torch.cuda.synchronize()
    med = st.median(dur)
    lentos = [t for d, t in zip(dur, ini) if d > 1.5 * med]
    # periodo: intervalo mediano entre inicios de "surtos" (blocos lentos separados por mais de 5 ms)
    surtos = [t for k, t in enumerate(lentos) if k == 0 or t - lentos[k - 1] > 5]
    gaps = [b - a for a, b in zip(surtos, surtos[1:])]
    ds = sorted(dur)
    r = dict(nome=NOME, cuda=CUDA, pin=numa, cpus=sorted(os.sched_getaffinity(0))[:4], blocos=len(dur),
             mediana_ms=round(med, 4), p99_ms=round(ds[int(0.99 * len(ds))], 4), max_ms=round(ds[-1], 3),
             frac_lentos=round(len(lentos) / len(dur), 4), tempo_perdido_pct=round(
                 100 * sum(d - med for d in dur if d > 1.5 * med) / sum(dur), 2),
             surtos=len(surtos), periodo_mediano_ms=round(st.median(gaps), 1) if gaps else None,
             surtos_ms=[round(t, 1) for t in surtos[:200]],
             parte_python=dict(mediana=round(st.median(py_t), 4), p99=round(sorted(py_t)[int(.99 * len(py_t))], 4),
                               perdido_pct=round(100 * sum(x - st.median(py_t) for x in py_t if x > 1.5 * st.median(py_t)) / sum(py_t), 2)),
             parte_cuda=(dict(mediana=round(st.median(gpu_t), 4), p99=round(sorted(gpu_t)[int(.99 * len(gpu_t))], 4),
                              perdido_pct=round(100 * sum(x - st.median(gpu_t) for x in gpu_t if x > 1.5 * st.median(gpu_t)) / sum(gpu_t), 2))
                         if CUDA else None))
    print("[osc]", json.dumps({k: v for k, v in r.items() if k != "surtos_ms"}), flush=True)
    os.makedirs(SAIDA, exist_ok=True)
    json.dump(dict(r, serie_dur=[round(d, 3) for d in dur], serie_ini=[round(t, 2) for t in ini],
                   serie_py=[round(x, 3) for x in py_t], serie_cuda=[round(x, 3) for x in gpu_t]),
              open(f"{SAIDA}/{NOME}.json", "w"))


if __name__ == "__main__":
    main()
