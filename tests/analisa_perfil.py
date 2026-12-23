#!/usr/bin/env python3
"""Le os perfis Nsight do perfil_ddp.srm e decompõe cada passo de treino (2 GPUs, DDP).

  python3 /v2/tests/analisa_perfil.py <rel.nsys-rep|rel.sqlite> [...] > PERFIL.md

Passo = intervalo entre dois inicios consecutivos do AdamW fundido numa GPU. Usa so passos
estaveis: a partir do 45o (depois da compilacao e da 1a epoca) e sem os que atravessam a
validacao (> 3x a mediana). Para cada GPU, mediana por passo de:
  GPU   tempo do passo, GPU ocupada (uniao dos kernels), so NCCL, ociosa
  CPU   fracao do passo em que a thread principal do processo esta RODANDO (escalonador do SO),
        tempo dentro de chamadas de lancamento e de sincronizacao do CUDA, kernels lancados
e as funcoes/modulos onde a thread principal passa o tempo (amostragem da CPU no passo).
Leitura: GPU ociosa + thread principal ~100% rodando + pouco tempo em sincronizacao = o passo
e limitado pela CPU (o host nao lanca trabalho rapido o bastante); GPU ociosa + thread
esperando em sincronizacao = limitado pela GPU/comunicacao.
"""
import collections
import os
import sqlite3
import subprocess
import sys
import tempfile

import numpy as np


def para_sqlite(caminho, tmp):
    if caminho.endswith(".sqlite"):
        return caminho
    out = os.path.join(tmp, os.path.basename(caminho).replace(".nsys-rep", ".sqlite"))
    subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", out, caminho],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out


def uniao(iv):
    """Comprimento da uniao de intervalos [(a,b)] ja recortados."""
    if not iv:
        return 0
    iv = sorted(iv)
    tot, (a0, b0) = 0, iv[0]
    for a, b in iv[1:]:
        if a > b0:
            tot += b0 - a0
            a0, b0 = a, b
        else:
            b0 = max(b0, b)
    return tot + b0 - a0


def recorta(arr_s, arr_e, a, b):
    i0 = np.searchsorted(arr_e, a)                       # termina depois de a (arr_e ordenado por e)
    return [(max(s, a), min(e, b)) for s, e in zip(arr_s[i0:], arr_e[i0:]) if s < b and e > a]


def analisa(db):
    c = db.cursor()
    s = dict(c.execute("select id, value from StringIds"))
    K = np.array(c.execute("select start, end, deviceId, shortName, demangledName, globalPid "
                           "from CUPTI_ACTIVITY_KIND_KERNEL").fetchall(), dtype=object)
    gpu = c.execute("select name from TARGET_INFO_GPU").fetchone()[0]
    out = {"gpu": gpu, "dev": {}}
    for d in sorted(set(K[:, 2])):
        kd = K[K[:, 2] == d]
        kd = kd[np.argsort(kd[:, 1].astype(np.int64))]                # por fim
        st, en = kd[:, 0].astype(np.int64), kd[:, 1].astype(np.int64)
        nome = [s.get(x, "") for x in kd[:, 3]]
        dem = [s.get(x, "") for x in kd[:, 4]]
        adam = np.sort(st[[("adam" in x.lower()) for x in dem]])
        if len(adam) < 60:
            continue
        cl = adam[np.r_[True, np.diff(adam) > 2_000_000]]             # 1o kernel de cada passo
        passos = list(zip(cl[:-1], cl[1:]))[45:]
        dur = np.array([b - a for a, b in passos])
        passos = [p for p, x in zip(passos, dur) if x < 3 * np.median(dur)]
        nccl = np.array([n.startswith("nccl") for n in nome])
        sn, en_n = st[nccl], en[nccl]
        o = np.argsort(en_n)
        sn, en_n = sn[o], en_n[o]
        gpid = int(collections.Counter(kd[:, 5]).most_common(1)[0][0])
        # thread principal do processo desta GPU = a que mais chama a API do CUDA
        rt = c.execute("select globalTid, count(*) from CUPTI_ACTIVITY_KIND_RUNTIME "
                       "where (globalTid & ~16777215) = ? group by globalTid order by 2 desc limit 1",
                       (gpid,)).fetchone()
        tid = rt[0]
        R = np.array(c.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME "
                               "where globalTid = ? order by end", (tid,)).fetchall(), dtype=np.int64)
        rnome = np.array([s.get(int(x), "") for x in R[:, 2]])
        lanc = np.array(["Launch" in x for x in rnome])
        sinc = np.array([("Synchronize" in x) or ("Memcpy" in x and "Async" not in x) for x in rnome])
        # escalonador: intervalos em que a thread principal esta rodando
        sch = c.execute("select start, isSchedIn from SCHED_EVENTS where globalTid = ? order by start",
                        (tid,)).fetchall()
        run_s, run_e, ini = [], [], None
        for t, sin in sch:
            if sin:
                ini = t
            elif ini is not None:
                run_s.append(ini)
                run_e.append(t)
                ini = None
        run_s, run_e = np.array(run_s, np.int64), np.array(run_e, np.int64)
        lin = []
        for a, b in passos:
            w = b - a
            busy = uniao(recorta(st, en, a, b))
            nc = uniao(recorta(sn, en_n, a, b))
            i0, i1 = np.searchsorted(R[:, 1], a), np.searchsorted(R[:, 0], b)
            rr, ll, ss = R[i0:i1], lanc[i0:i1], sinc[i0:i1]
            cpu = uniao(recorta(run_s, run_e, a, b)) if len(run_s) else float("nan")
            lin.append((w, busy, nc, w - busy, cpu,
                        float(np.sum(np.minimum(rr[ll, 1], b) - np.maximum(rr[ll, 0], a))),
                        float(np.sum(np.minimum(rr[ss, 1], b) - np.maximum(rr[ss, 0], a))), int(ll.sum())))
        L = np.array(lin, dtype=np.float64)
        med = np.median(L, axis=0)
        # amostragem da CPU na thread principal, nos passos estaveis
        a0, b1 = passos[0][0], passos[-1][1]
        amos = c.execute("select ce.id from COMPOSITE_EVENTS ce where ce.globalTid = ? and ce.start between ? and ?",
                         (tid, int(a0), int(b1))).fetchall()
        mods, funcs = collections.Counter(), collections.Counter()
        ids = [x[0] for x in amos]
        for k in range(0, len(ids), 900):
            q = ",".join("?" * len(ids[k:k + 900]))
            for sym, mod in c.execute(f"select symbol, module from SAMPLING_CALLCHAINS where stackDepth = 0 "
                                      f"and id in ({q})", ids[k:k + 900]):
                mods[os.path.basename(s.get(mod, "?"))] += 1
                funcs[s.get(sym, "?")[:70]] += 1
        out["dev"][int(d)] = dict(n=len(passos), passo=med[0] / 1e6, ocupada=med[1] / 1e6, nccl=med[2] / 1e6,
                                  ociosa=med[3] / 1e6, cpu_rodando=med[4] / med[0], lanc_ms=med[5] / 1e6,
                                  sinc_ms=med[6] / 1e6, kernels=med[7], amostras=len(ids),
                                  modulos=mods.most_common(6), funcoes=funcs.most_common(8))
    return out


def main():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as tmp:
        print("# Perfil do passo de treino com 2 GPUs (DDP) — GH200 × H100\n")
        print("Mediana por passo estável (a partir do 45º, sem validação). ms = milissegundos.\n")
        print("| relatório | GPU | GPU# | passos | passo (ms) | GPU ocupada | só NCCL | GPU ociosa | "
              "thread principal rodando | em lançamentos (ms) | em sincronização (ms) | kernels/passo |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        det = []
        for rep in sys.argv[1:]:
            r = analisa(sqlite3.connect(para_sqlite(rep, tmp)))
            nome = "/".join(rep.split("/")[-2:]).replace(".nsys-rep", "")
            for d, v in r["dev"].items():
                print(f"| {nome} | {r['gpu']} | {d} | {v['n']} | {v['passo']:.1f} | {v['ocupada']:.1f} | "
                      f"{v['nccl']:.1f} | {v['ociosa']:.1f} | {v['cpu_rodando']:.0%} | {v['lanc_ms']:.1f} | "
                      f"{v['sinc_ms']:.1f} | {v['kernels']:.0f} |")
                det.append((nome, d, v))
        print("\n## Onde a thread principal passa o tempo (amostras da CPU nos passos estáveis, quadro do topo)\n")
        for nome, d, v in det:
            print(f"**{nome} GPU{d}** ({v['amostras']} amostras) — módulos: "
                  + ", ".join(f"{m} {n}" for m, n in v["modulos"]))
            print("funções: " + "; ".join(f"`{f}` {n}" for f, n in v["funcoes"]) + "\n")


def threads(db, janela_passos=60):
    """Por processo (rank): threads mais ativas na janela estavel e bloqueios da thread principal."""
    c = db.cursor()
    s = dict(c.execute("select id, value from StringIds"))
    nomes = {t: s.get(n, "?") for n, _p, t in c.execute("select nameId, priority, globalTid from ThreadNames")}
    out = {}
    for d, gpid in c.execute("select deviceId, globalPid from CUPTI_ACTIVITY_KIND_KERNEL group by deviceId"):
        st = np.array([x[0] for x in c.execute(
            "select k.start from CUPTI_ACTIVITY_KIND_KERNEL k where k.deviceId = ? and k.demangledName in "
            "(select id from StringIds where value like '%Adam%') order by k.start", (d,))], np.int64)
        cl = st[np.r_[True, np.diff(st) > 2_000_000]]
        a, b = int(cl[-janela_passos]), int(cl[-2])
        principal = c.execute("select globalTid from CUPTI_ACTIVITY_KIND_RUNTIME where (globalTid & ~16777215) = ? "
                              "group by globalTid order by count(*) desc limit 1", (gpid,)).fetchone()[0]
        ativ = collections.Counter()
        for tid, t0, sin in c.execute("select globalTid, start, isSchedIn from SCHED_EVENTS where (globalTid & ~16777215) = ? "
                                      "and start between ? and ? order by globalTid, start", (gpid, a, b)):
            ativ[tid] += (-t0 if sin else t0)
        # (aproximacao: soma(out) - soma(in); fronteiras da janela ignoradas)
        top = [(nomes.get(t, str(t & 16777215)), v / (b - a), t == principal) for t, v in ativ.most_common(6) if v > 0]
        bloq = collections.Counter()
        for nid, t0, t1 in c.execute("select nameId, start, end from OSRT_API where globalTid = ? and start between ? and ?",
                                     (principal, a, b)):
            bloq[s.get(nid, "?")] += t1 - t0
        out[int(d)] = dict(threads=top, bloqueios=[(k, v / 1e6 / (janela_passos - 2)) for k, v in bloq.most_common(6)])
    return out


def main_threads():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as tmp:
        print("\n## Threads do processo de cada GPU (fração da janela rodando) e bloqueios da thread principal\n")
        for rep in sys.argv[1:]:
            nome = "/".join(rep.split("/")[-2:]).replace(".nsys-rep", "")
            for d, v in threads(sqlite3.connect(para_sqlite(rep, tmp))).items():
                print(f"**{nome} GPU{d}** threads: " + "; ".join(
                    f"{'*' if p else ''}{n} {f:.0%}" for n, f, p in v["threads"]))
                print("bloqueios da principal (ms/passo): " + "; ".join(f"{k} {x:.1f}" for k, x in v["bloqueios"]) + "\n")


if __name__ == "__main__":
    main_threads() if os.environ.get("THREADS") == "1" else main()
