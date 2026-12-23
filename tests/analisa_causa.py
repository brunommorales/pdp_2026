"""Resumo de gh200_causa.srm: por condicao, o clock real de cada sonda (nucleos 71 e 36 no modulo da GPU 0, 143 no da
GPU 1) e, do lado do sistema, se o kernel mexeu no teto/piso do cpufreq, se o firmware mudou os registros CPPC e se
algum resfriamento termico ligou; o clock entregue segundo os contadores CPPC (feedback_ctrs) confere a sonda.
    python3 v2/tests/analisa_causa.py v2/results/gh200_host/causa_<...>
"""
import json
import os
import statistics as st
import sys

D = sys.argv[1]
REF_PERF = 111   # acpi_cppc/reference_perf (o mesmo em todos os nucleos vistos)


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


def sonda(nome, n):
    p = os.path.join(D, f"{nome}_n{n}.json")
    if not os.path.exists(p):
        return []
    r = json.load(open(p))
    return [(r["t0_epoch"] + t / 1000, g) for t, g, _ in r["serie"]]


def est(v):
    if not v:
        return dict(media=None, p05=None, baixo=None)
    s = sorted(v)
    return dict(media=round(st.mean(v), 2), p05=round(s[len(s) // 20], 2), baixo=round(sum(x < 2.6 for x in v) / len(v), 2))


osr = jl(os.path.join(D, "causa_os.jsonl"))[1:]
amos = jl(os.path.join(D, "causa_amostras.jsonl"))
nucs = [k for k in (osr[0] if osr else {}) if k.isdigit()]
res = {}
print(f"{'condicao':15s} " + " ".join(f"{'n' + n + ' med':>9s} {'<2,6':>5s}" for n in nucs)
      + f" {'cppc71':>7s} {'util%':>5s} {'gpuW':>5s} {'modW':>5s}  teto/piso/CPPC mudaram?  resfriamento")
for c in jl(os.path.join(D, "condicoes.jsonl")):
    ini, fim = c["inicio"], c["inicio"] + c["seg"]
    lin = {}
    for n in nucs:
        lin[n] = est([g for t, g in sonda(c["nome"], n) if ini + 0.5 <= t < fim])
    w = [r for r in osr if ini + 0.5 <= r["t"] < fim]
    mud = {}
    for n in nucs:
        for k in ("mx", "mn", "hp", "np"):
            vals = sorted({r[n].get(k) for r in w if n in r})
            if len(vals) > 1:
                mud[f"{n}.{k}"] = vals
    resf = [r["resf"] for r in w if r.get("resf")]
    # clock entregue pelo CPPC no nucleo 71 (janelas de 20 ms)
    entregue = []
    for a, b in zip(w[:-1], w[1:]):
        x, y = a.get("71"), b.get("71")
        if x and y and "ref" in x and y["ref"] > x["ref"]:
            entregue.append((y["dl"] - x["dl"]) / (y["ref"] - x["ref"]) * REF_PERF * (y["mx"] / 1000 / y["np"]) / 1000)
    a = [r for r in amos if ini + 0.5 <= r["t"] < fim]
    m = lambda k: round(st.mean([r[k] for r in a if r.get(k) is not None]), 0) if a else None
    res[c["nome"]] = dict(sondas=lin, cppc_71=round(st.mean(entregue), 2) if entregue else None,
                          cppc_71_baixo=round(sum(x < 2.6 for x in entregue) / len(entregue), 2) if entregue else None,
                          mudancas=mud, resfriamento=resf[:3], util=m("util"), gpu_w=m("gpu"), mod_w=m("mod"),
                          grace_w=m("grace"), mod_out_w=m("mod_out"))
    r = res[c["nome"]]
    print(f"{c['nome']:15s} " + " ".join(f"{str(lin[n]['media']):>9s} {str(lin[n]['baixo']):>5s}" for n in nucs)
          + f" {str(r['cppc_71']):>7s} {str(r['util']):>5s} {str(r['gpu_w']):>5s} {str(r['mod_w']):>5s}  "
          + f"{str(mud) if mud else 'nao':24s} {len(resf)}")
json.dump(res, open(os.path.join(D, "resumo.json"), "w"), indent=1)
