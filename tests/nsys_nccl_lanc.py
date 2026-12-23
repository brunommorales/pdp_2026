"""A partir de um perfil do Nsight Systems exportado em SQLite (DDP com 2 GPUs):
  1. kernels do NCCL: nome, GPU onde rodam, quantos e quanto tempo por passo (a reducao e na GPU?);
  2. custo de cada lancamento de kernel na CPU (cudaLaunchKernel/cuLaunchKernel), por processo e thread;
  3. memcpy entre host e GPU feitos pelo NCCL (se a reducao passasse pela CPU, apareceriam aqui).
    python3 nsys_nccl_lanc.py perfil.sqlite
"""
import collections
import sqlite3
import statistics as st
import sys

db = sqlite3.connect(sys.argv[1])
c = db.cursor()
S = dict(c.execute("select id, value from StringIds"))
TN = {t: S.get(n, "?") for n, p, t in c.execute("select nameId, priority, globalTid from ThreadNames")}

print("== 1. kernels do NCCL por GPU")
rows = c.execute("select deviceId, demangledName, count(*), sum(end-start), globalPid from CUPTI_ACTIVITY_KIND_KERNEL "
                 "group by deviceId, demangledName").fetchall()
dev_pid = {}
for dev, nid, n, tot, gpid in rows:
    dev_pid[dev] = gpid
    nome = S.get(nid, "?")
    if "nccl" in nome.lower():
        print(f"  GPU {dev}: {nome[:90]:90s} n={n:6d} total={tot / 1e6:9.1f} ms  media={tot / n / 1e3:8.1f} us")
# passos pela chamada do AdamW (mesmo criterio de analisa_perfil.py)
for dev in sorted(dev_pid):
    adam = sorted(s for (s,) in c.execute(
        "select k.start from CUPTI_ACTIVITY_KIND_KERNEL k where k.deviceId=? and k.demangledName in "
        "(select id from StringIds where lower(value) like '%adam%')", (dev,)))
    if len(adam) < 50:
        continue
    cl = [adam[0]] + [adam[i] for i in range(1, len(adam)) if adam[i] - adam[i - 1] > 2_000_000]
    passos = list(zip(cl[:-1], cl[1:]))[45:]
    med = st.median(b - a for a, b in passos)
    passos = [(a, b) for a, b in passos if b - a < 3 * med]
    a0, b0 = passos[0][0], passos[-1][1]
    nccl = c.execute("select sum(min(end,?)-max(start,?)) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName "
                     "where k.deviceId=? and lower(s.value) like '%nccl%' and k.end>? and k.start<?",
                     (b0, a0, dev, a0, b0)).fetchone()[0] or 0
    print(f"  GPU {dev}: passo mediano {med / 1e6:.1f} ms; kernels NCCL ocupam {nccl / len(passos) / 1e6:.1f} ms por passo "
          f"({len(passos)} passos)")

print("== 2. custo do lancamento na CPU (API do CUDA), por processo e thread")
R = c.execute("select r.globalTid, s.value, r.end-r.start from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId "
              "where s.value like '%LaunchKernel%'").fetchall()
por = collections.defaultdict(list)
for tid, nome, d in R:
    por[(tid >> 24, TN.get(tid, str(tid & 0xFFFFFF)), nome.split("_")[0])].append(d)
gpu_do_pid = {v >> 24: k for k, v in dev_pid.items()}
for (pid, th, nome), ds in sorted(por.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
    if len(ds) < 1000:
        continue
    ds.sort()
    print(f"  processo da GPU {gpu_do_pid.get(pid, '?')} thread {th:18s} {nome:22s} n={len(ds):7d} "
          f"mediana={ds[len(ds) // 2] / 1e3:6.2f} us  p90={ds[int(.9 * len(ds))] / 1e3:7.2f} us")

print("== 3. copias de memoria (host <-> GPU e GPU <-> GPU)")
KIND = {1: "H->D", 2: "D->H", 8: "D->D", 10: "P->P"}
try:
    for dev, k, n, b, t in c.execute("select deviceId, copyKind, count(*), sum(bytes), sum(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY "
                                      "group by deviceId, copyKind"):
        print(f"  GPU {dev}: {KIND.get(k, k):5s} n={n:6d} {b / 2**20:10.1f} MiB  {t / 1e6:8.1f} ms")
except sqlite3.OperationalError as e:
    print("  (sem tabela de memcpy:", e, ")")
