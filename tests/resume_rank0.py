"""Resumo do teste do rank 0 (v2/tests/rank0.srm).

    python3 resume_rank0.py <pasta do teste>

Por execucao: vazao media das epocas 2-4 (log do motor), aceleracao sobre 1 GPU, utilizacao e
potencia medianas de cada GPU fisica durante o treino (amostras em que alguma GPU esta >= 80%),
qual GPU fica sem trabalho e qual rank a dirige; em que no NUMA rodaram as threads de cada
rank (principal, autograd, todas as ocupadas) e onde esta a memoria dele.
"""
import collections
import csv
import glob
import os
import re
import statistics as st
import sys

D = sys.argv[1]
ORDEM = ["um_1", "ctrl_1", "fixa_1", "troca_1", "ctrl_2", "fixa_2", "troca_2"]


def le_lista(txt):
    s = set()
    for parte in txt.strip().split(","):
        if parte:
            a, _, b = parte.partition("-")
            s.update(range(int(a), int(b or a) + 1))
    return s


CPU_NUMA = {}
for d in glob.glob("/sys/devices/system/node/node*"):
    try:
        for c in le_lista(open(f"{d}/cpulist").read()):
            CPU_NUMA[c] = int(d.rsplit("node", 1)[1])
    except (OSError, ValueError):
        pass
GPU_NUMA = {}
for ln in open(f"{D}/mapa.txt"):
    p = ln.split()
    GPU_NUMA[p[1]] = p[-1]


def braco(nome):
    kv = dict(x.split("=", 1) for x in open(f"{D}/braco_{nome}.txt").read().split())
    return int(kv["ng"]), kv["bind"], kv["cvd"].split(",")


def vazao(nome):
    v = {}
    for ln in open(f"{D}/{nome}.log", errors="replace"):
        m = re.search(r"\[E(\d+)/\d+\].*?thr=(\d+)", ln)
        if m:
            v[int(m.group(1))] = float(m.group(2))
    xs = [v[e] for e in (2, 3, 4) if e in v]
    return st.mean(xs) if xs else float("nan")


def gpus(nome):
    por_t = collections.defaultdict(dict)
    try:
        for row in csv.reader(open(f"{D}/gpu_{nome}.csv")):
            try:
                por_t[row[0].strip()][row[1].strip()] = (float(row[2]), float(row[3]))
            except (IndexError, ValueError):
                pass
    except OSError:
        return {}
    ativos = [g for g in por_t.values() if g and max(u for u, _ in g.values()) >= 80]
    res = {}
    for idx in sorted({i for g in ativos for i in g}):
        us = [g[idx][0] for g in ativos if idx in g]
        ps = [g[idx][1] for g in ativos if idx in g]
        res[idx] = (st.median(us), st.median(ps), len(us))
    return res


def dist(cpus):
    c = collections.Counter(CPU_NUMA.get(x, -1) for x in cpus)
    n = sum(c.values()) or 1
    return " ".join(f"N{k}:{100 * v / n:.0f}%" for k, v in sorted(c.items())) or "-"


def threads(nome):
    por_rank = collections.defaultdict(lambda: {"principal": [], "autograd": [], "ocupadas": []})
    ultimo = {}
    linhas = []
    try:
        for ln in open(f"{D}/thr_{nome}.txt"):
            p = ln.split()
            if len(p) >= 7:
                linhas.append(p)
                ultimo[(p[1], p[3])] = float(p[5])
    except OSError:
        return {}
    for t, r, pid, tid, cpu, pcpu, comm in (x[:7] for x in linhas):
        cpu = int(cpu)
        if tid == pid:
            por_rank[r]["principal"].append(cpu)
        if comm.startswith("pt_autograd"):
            por_rank[r]["autograd"].append(cpu)
        if ultimo.get((r, tid), 0) >= 20:
            por_rank[r]["ocupadas"].append(cpu)
    return por_rank


def memoria(nome):
    res = {}
    try:
        for ln in open(f"{D}/numa_{nome}.txt"):
            p = ln.split()
            if len(p) >= 3 and p[0] == "rank":
                c = {k: int(v) for k, v in (x.split("=") for x in p[2:])}
                n = sum(c.values()) or 1
                top = sorted(c.items(), key=lambda kv: -kv[1])[:3]
                res[p[1]] = " ".join(f"{k}:{100 * v / n:.0f}%" for k, v in top)
    except OSError:
        pass
    return res


print(open(f"{D}/cabecalho.txt").read().split("\n")[0])
nomes = [n for n in ORDEM if os.path.exists(f"{D}/braco_{n}.txt")]
v1 = vazao("um_1") if "um_1" in nomes else float("nan")
print(f"\n{'execucao':9s} {'img/s':>6s} {'acel':>5s}  GPU fisica: util% / W (rank)        GPU sem trabalho")
resumo = collections.defaultdict(list)
for n in nomes:
    ng, bind, cvd = braco(n)
    v = vazao(n)
    g = gpus(n)
    rank_de = {c: k for k, c in enumerate(cvd)}
    txt = "  ".join(f"G{i}: {u:3.0f}/{p:3.0f} (r{rank_de.get(i, '-')})" for i, (u, p, _) in g.items())
    parada = "-"
    if ng == 2 and len(g) == 2:
        (ia, a), (ib, b) = sorted(g.items(), key=lambda kv: kv[1][0])
        parada = f"G{ia} = rank {rank_de.get(ia, '?')}" if b[0] - a[0] >= 15 else "equilibrado"
    print(f"{n:9s} {v:6.0f} {v / v1:5.2f}  {txt:36s} {parada}")
    resumo[n.split("_")[0]].append(v)

print("\nonde rodam as threads e onde esta a memoria de cada rank (N = no NUMA; GPU = no da GPU do rank)")
for n in nomes:
    ng, bind, cvd = braco(n)
    th, me = threads(n), memoria(n)
    for r in sorted(th):
        gpu = cvd[int(r)] if int(r) < len(cvd) else "?"
        x = th[r]
        print(f"{n:9s} rank {r} GPU{gpu} (N{GPU_NUMA.get(gpu, '?')}): principal {dist(x['principal'])} | "
              f"autograd {dist(x['autograd'])} | ocupadas {dist(x['ocupadas'])} | memoria {me.get(r, '-')}")

print("\nmedia por braco (img/s; aceleracao sobre 1 GPU)")
for k in ("um", "ctrl", "fixa", "troca"):
    if resumo.get(k):
        m = st.mean(resumo[k])
        print(f"  {k:6s} {m:6.0f}  {m / v1:5.2f}x   ({', '.join(f'{x:.0f}' for x in resumo[k])})")
if resumo.get("fixa") and resumo.get("ctrl"):
    print(f"  fixa/ctrl = {st.mean(resumo['fixa']) / st.mean(resumo['ctrl']):.2f}")
