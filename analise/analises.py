"""Analises do enquadramento 'energia ate a qualidade clinica'.

  etc_por_execucao   energia (e tempo) ate o 1o atingimento do alvo clinico em A,
                     qualidade em B nesse ponto, fracao da energia gasta depois
  resumo_celulas     agregado por celula (bateria x arquitetura x dataset x abordagem)
  efeitos_decisoes   efeito multiplicativo de CADA decisao na energia ate o alvo, em
                     pares com a mesma semente/celula (razao geometrica + IC bootstrap)
  decomposicao       quanto da variacao de log(energia ate o alvo) cada fator explica
                     (R2 parcial por remocao do termo)
  seletor            escolher a configuracao mais barata usando so as k 1as epocas;
                     arrependimento em relacao a melhor escolha possivel
  politicas_parada   energia economizada x perda clinica (em B) de regras de parada
  preco_velocidade   Wh a mais por minuto economizado ao escalar
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import curve_fit

from dados import ALVO_PRINCIPAL, ALVOS, ANALISE, alvo_atingido, alvo_metrica, alvo_resolvido

CHAVE_CEL = ("bateria", "ngpus", "arch", "dataset", "abordagem")


# ------------------------------------------------------------ por execucao --
def _primeira(mask):
    """Indice da 1a epoca True por linha (k divisoes); -1 se nunca."""
    hit = mask.any(1)
    return np.where(hit, mask.argmax(1), -1)


def etc_por_execucao(runs, alvos=tuple(ALVOS) + (ANALISE,)):
    linhas = []
    for r in runs:
        m = r["m"]
        Ec, Tc = np.cumsum(r["E_ep"]), np.cumsum(r["T_ep"])
        Etot = Ec[-1]
        base = {k: r[k] for k in ("bateria", "ngpus", "arch", "dataset", "abordagem", "familia",
                                  "framework", "execucao", "run", "seed")}
        base.update(E_200_kwh=Etot / 3.6e6, E_fixa_kwh=r["energia_fixa_j"] / 3.6e6,
                    E_exec_kwh=r["run_energy_j"] / 3.6e6, test_auc=r["test_auc"],
                    test_sens_vt=r["test_sens_vt"], test_spec_vt=r["test_spec_vt"],
                    melhor_epoca=r["best_epoch"], vazao=r["throughput"])
        for alvo in alvos:
            e = _primeira(alvo_atingido(m, alvo, r["dataset"]))
            ok = e >= 0
            d = dict(base, alvo=alvo, alvo_usado=alvo_resolvido(alvo, r["dataset"]), frac_atinge=float(ok.mean()))
            if ok.any():
                ee = e[ok]
                i = np.where(ok)[0]
                d.update(epoca_alvo=float(np.median(ee)),
                         etc_kwh=float(np.median(Ec[ee])) / 3.6e6,
                         etc_total_kwh=(float(np.median(Ec[ee])) + r["energia_fixa_j"]) / 3.6e6,
                         tempo_alvo_min=float(np.median(Tc[ee])) / 60,
                         frac_energia_apos=1 - float(np.median(Ec[ee])) / Etot,
                         aucB=float(np.mean(m["aucB"][i, ee])),
                         sens85B=float(np.mean(m["sens85B"][i, ee])), spec85B=float(np.mean(m["spec85B"][i, ee])),
                         sens95B=float(np.mean(m["sens95B"][i, ee])), spec95B=float(np.mean(m["spec95B"][i, ee])))
            linhas.append(d)
    return linhas


def _agrupa(linhas, chave):
    g = {}
    for l in linhas:
        g.setdefault(tuple(l[k] for k in chave), []).append(l)
    return g


def resumo_celulas(etc, alvo=ANALISE):
    out = []
    princ = _agrupa([l for l in etc if l["alvo"] == ALVO_PRINCIPAL], CHAVE_CEL)
    for k, ls in sorted(_agrupa([l for l in etc if l["alvo"] == alvo], CHAVE_CEL).items()):
        hit = [l for l in ls if "etc_kwh" in l]
        v = np.array([l["etc_kwh"] for l in hit])
        d = dict(zip(CHAVE_CEL, k), n=len(ls), alvo_usado=ls[0]["alvo_usado"],
                 atinge=float(np.mean([l["frac_atinge"] for l in ls])),
                 atinge_principal=float(np.mean([l["frac_atinge"] for l in princ.get(k, [])] or [0.0])),
                 E_200_kwh=float(np.median([l["E_200_kwh"] for l in ls])),
                 test_auc=float(np.mean([l["test_auc"] for l in ls])),
                 test_auc_dp=float(np.std([l["test_auc"] for l in ls], ddof=1)) if len(ls) > 1 else 0.0)
        if len(v):
            d.update(etc_kwh=float(np.median(v)), etc_p25=float(np.percentile(v, 25)), etc_p75=float(np.percentile(v, 75)),
                     etc_total_kwh=float(np.median([l["etc_total_kwh"] for l in hit])),
                     epoca_alvo=float(np.median([l["epoca_alvo"] for l in hit])),
                     tempo_alvo_min=float(np.median([l["tempo_alvo_min"] for l in hit])),
                     frac_energia_apos=float(np.median([l["frac_energia_apos"] for l in hit])),
                     aucB=float(np.mean([l["aucB"] for l in hit])), spec85B=float(np.mean([l["spec85B"] for l in hit])),
                     sens85B=float(np.mean([l["sens85B"] for l in hit])))
        out.append(d)
    return out


# ------------------------------------------------------- efeito das decisoes --
CONTRASTES = [
    # (nome do efeito, decisao, abordagem tratada, abordagem referencia)
    ("execucao opt/base", "CNN PyTorch", "pytorch_opt", "pytorch_base"),
    ("execucao opt/base", "CNN TensorFlow", "tensorflow_opt", "tensorflow_base"),
    ("execucao opt/base", "Hibrido", "hybrid_opt", "hybrid"),
    ("framework TF/PT", "CNN base", "tensorflow_base", "pytorch_base"),
    ("framework TF/PT", "CNN opt", "tensorflow_opt", "pytorch_opt"),
    ("modelo pre-treinado", "Hibrido/CNN (FP32 eager)", "hybrid", "pytorch_base"),
    ("modelo pre-treinado", "Hibrido/CNN (BF16 + compile)", "hybrid_opt", "pytorch_opt"),
    ("modelo pre-treinado", "Fundacao/CNN base*", "retfound_green", "pytorch_base"),
    ("modelo pre-treinado", "Fundacao/CNN opt*", "retfound_green", "pytorch_opt"),
]


def _razao_geo(pares, rng, nboot=2000):
    r = np.log([a / b for a, b in pares])
    if len(r) == 0:
        return np.nan, np.nan, np.nan
    bs = [np.exp(rng.choice(r, len(r)).mean()) for _ in range(nboot)] if len(r) > 1 else [np.exp(r.mean())]
    return float(np.exp(r.mean())), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def efeitos_decisoes(etc, alvo=ANALISE, campo="etc_kwh", semente=7):
    rng = np.random.default_rng(semente)
    ls = [l for l in etc if l["alvo"] == alvo]
    idx = {(l["bateria"], l["ngpus"], l["arch"], l["dataset"], l["abordagem"], l["run"]): l for l in ls}
    out = []

    def junta(nome, decisao, chave_t, chave_r, filtro=lambda k: True):
        pares, so_um = [], 0
        for k, lt in idx.items():
            if not chave_t(k) or not filtro(k):
                continue
            lr = idx.get(chave_r(k))
            if lr is None:
                continue
            if campo in lt and campo in lr:
                pares.append((lt[campo], lr[campo]))
            elif (campo in lt) != (campo in lr):
                so_um += 1
        g, lo, hi = _razao_geo(pares, rng)
        out.append(dict(efeito=nome, decisao=decisao, pares=len(pares), so_um_atinge=so_um,
                        razao=g, ic95_inf=lo, ic95_sup=hi))

    for nome, dec, t, ref in CONTRASTES:
        junta(nome, dec, lambda k, t=t: k[4] == t, lambda k, ref=ref: k[:4] + (ref, k[5]))
    escalas = sorted({l["ngpus"] for l in ls})
    for n in escalas:
        if n == 1:
            continue
        for ap in sorted({l["abordagem"] for l in ls}):
            junta(f"escala {n}/1 GPU", ap, lambda k, n=n, ap=ap: k[1] == n and k[4] == ap,
                  lambda k: (_bat(idx, 1, k),) + (1,) + k[2:])
    archs = sorted({l["arch"] for l in ls})
    if {"GH200", "H100"} <= set(archs):
        for ap in sorted({l["abordagem"] for l in ls}):
            junta("arquitetura H100/GH200", ap, lambda k, ap=ap: k[2] == "H100" and k[4] == ap,
                  lambda k: k[:2] + ("GH200",) + k[3:])
    return out


def _bat(idx, n, k):
    """Bateria em que esta a celula de n GPUs com o mesmo resto da chave."""
    for kk in idx:
        if kk[1] == n and kk[2:] == k[2:]:
            return kk[0]
    return None


# ------------------------------------------------------------- decomposicao --
def decomposicao(etc, alvo=ANALISE, campo="etc_kwh"):
    ls = [l for l in etc if l["alvo"] == alvo and campo in l and l[campo] > 0]
    if len(ls) < 10:
        return []
    y = np.log([l[campo] for l in ls])
    fatores = [f for f in ("abordagem", "ngpus", "arch", "dataset") if len({l[f] for l in ls}) > 1]
    termos = [(f,) for f in fatores] + [("abordagem", f) for f in fatores if f != "abordagem" and "abordagem" in fatores]

    def X(ts):
        cols = [np.ones(len(ls))]
        for t in ts:
            niveis = sorted({tuple(l[f] for f in t) for l in ls}, key=str)
            for nv in niveis[1:]:
                cols.append(np.array([tuple(l[f] for f in t) == nv for l in ls], float))
        return np.stack(cols, 1)

    def r2(ts):
        A = X(ts)
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ beta
        return 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))

    full = r2(termos)
    out = [dict(termo="modelo completo", r2=full, r2_parcial=np.nan)]
    for t in termos:
        sem = r2([u for u in termos if u != t])
        out.append(dict(termo=" x ".join(t), r2=sem, r2_parcial=(full - sem) / (1 - sem) if sem < 1 else np.nan,
                        queda_r2=full - sem))
    return out


# ------------------------------------------------------------------ seletor --
def _sat(e, a, b, c):
    return a - b * np.exp(-c * e)


def _prever_epoca(serie, limiar, emax=200):
    """Extrapola a serie (maximo acumulado) com a - b*exp(-c e); 1a epoca prevista >= limiar."""
    e = np.arange(1, len(serie) + 1, dtype=float)
    yv = np.maximum.accumulate(serie)
    if yv[-1] >= limiar:
        return int(np.argmax(yv >= limiar))
    try:
        p, _ = curve_fit(_sat, e, yv, p0=(min(1.0, yv[-1] + 0.05), max(1e-3, yv[-1] - yv[0] + 1e-3), 0.2),
                         bounds=([0, 0, 1e-4], [1.0, 2.0, 5.0]), maxfev=5000)
        ee = np.arange(len(serie) + 1, emax + 1, dtype=float)
        ok = _sat(ee, *p) >= limiar
        return int(ee[np.argmax(ok)] - 1) if ok.any() else emax * 10
    except Exception:
        return emax * 10


def seletor(runs, etc, alvo=ANALISE, ks=(1, 2, 3, 5, 10, 20), ngpus=1):
    """Instancia = (bateria, arquitetura, dataset, execucao k) com as 7 abordagens em `ngpus`."""
    verdade = {(l["bateria"], l["arch"], l["dataset"], l["run"], l["abordagem"]): l
               for l in etc if l["alvo"] == alvo and l["ngpus"] == ngpus}
    rmap = {(r["bateria"], r["arch"], r["dataset"], r["run"], r["abordagem"]): r for r in runs if r["ngpus"] == ngpus}
    inst = _agrupa([dict(bateria=k[0], arch=k[1], dataset=k[2], run=k[3], ap=k[4]) for k in rmap],
                   ("bateria", "arch", "dataset", "run"))
    linhas = []
    for ik, membros in inst.items():
        aps = sorted(m["ap"] for m in membros)
        if len(aps) < 2:
            continue
        R = {ap: rmap[ik + (ap,)] for ap in aps}
        V = {ap: verdade[ik + (ap,)] for ap in aps}
        etc_v = {ap: (V[ap]["etc_kwh"] if "etc_kwh" in V[ap] else np.inf) for ap in aps}
        oraculo = min(etc_v.values())
        if not np.isfinite(oraculo):
            continue

        def custo(escolha, perfil=0.0):
            v = etc_v[escolha]
            falhou = not np.isfinite(v)
            return (R[escolha]["E_ep"].sum() / 3.6e6 if falhou else v) + perfil, falhou

        for ap in aps:   # baselines fixas (sem perfilamento)
            c, f = custo(ap)
            linhas.append(dict(inst=ik, metodo=f"sempre {ap}", k=0, arrependimento=c / oraculo - 1, falhou=f))
        for k in ks:
            perfil = {ap: R[ap]["E_ep"][:k].sum() / 3.6e6 for ap in aps}
            # energia por epoca medida nas k epocas -> escolha ingenua "a mais barata por epoca"
            ep_barata = min(aps, key=lambda ap: perfil[ap] / k)
            pred = {}
            for ap in aps:
                chave, limiar = alvo_metrica(alvo, R[ap]["dataset"])
                serie = R[ap]["m"][chave][:, :k].mean(0)
                e_hit = _prever_epoca(serie, limiar)
                pred[ap] = (perfil[ap] / k) * (e_hit + 1)
            esc = min(aps, key=lambda ap: pred[ap])
            outros = sum(perfil[a] for a in aps if a != esc)
            c, f = custo(esc, outros)
            linhas.append(dict(inst=ik, metodo="preditor (perfil k epocas)", k=k, escolha=esc,
                               arrependimento=c / oraculo - 1, falhou=f))
            outros = sum(perfil[a] for a in aps if a != ep_barata)
            c, f = custo(ep_barata, outros)
            linhas.append(dict(inst=ik, metodo="menor energia/epoca (perfil k)", k=k, escolha=ep_barata,
                               arrependimento=c / oraculo - 1, falhou=f))
    return linhas


def resumo_seletor(linhas):
    out = []
    for (met, k), ls in sorted(_agrupa(linhas, ("metodo", "k")).items(), key=lambda x: (x[0][0], x[0][1])):
        a = np.array([l["arrependimento"] for l in ls])
        out.append(dict(metodo=met, k=k, instancias=len(ls), arrep_mediana=float(np.median(a)),
                        arrep_p90=float(np.percentile(a, 90)), falha=float(np.mean([l["falhou"] for l in ls]))))
    return out


# ----------------------------------------------------------- politicas parada --
def _parada(auc, mask_alvo, politica):
    """(epoca de parada, epoca do checkpoint) para uma divisao."""
    E = len(auc)
    if politica == "fixo200":
        return E - 1, int(np.argmax(auc))
    if politica.startswith("pac"):
        p = int(politica[3:])
        best, be = -1, 0
        for e in range(E):
            if auc[e] > best:
                best, be = auc[e], e
            elif e - be >= p:
                return e, be
        return E - 1, be
    if politica == "alvo":
        e = int(np.argmax(mask_alvo)) if mask_alvo.any() else E - 1
        return e, (e if mask_alvo.any() else int(np.argmax(auc)))
    if politica.startswith("alvo+pac"):
        p = int(politica[8:])
        if not mask_alvo.any():
            return E - 1, int(np.argmax(auc))
        e0 = int(np.argmax(mask_alvo))
        best, be = auc[e0], e0
        for e in range(e0, E):
            if auc[e] > best:
                best, be = auc[e], e
            elif e - be >= p:
                return e, be
        return E - 1, be
    raise ValueError(politica)


POLITICAS = ["fixo200", "pac20", "pac10", "pac5", "alvo", "alvo+pac10"]


def _alvo_em_B(m, alvo, ds, i, e):
    """O checkpoint cumpre o alvo na metade B (com o limiar fixado em A)?"""
    chave, limiar = alvo_metrica(alvo, ds)
    if chave == "spec95A":
        return m["sens95B"][i, e] >= 0.95 - 0.02 and m["spec95B"][i, e] >= limiar
    if chave == "spec85A":
        return m["sens85B"][i, e] >= 0.85 and m["spec85B"][i, e] >= limiar
    return m["aucB"][i, e] >= limiar


def politicas_parada(runs, alvo=ANALISE):
    linhas = []
    for r in runs:
        m = r["m"]
        mask = alvo_atingido(m, alvo, r["dataset"])
        Ec = np.cumsum(r["E_ep"])
        for pol in POLITICAS:
            for i in range(m["aucA"].shape[0]):
                pe, ck = _parada(m["aucA"][i], mask[i], pol)
                linhas.append(dict(abordagem=r["abordagem"], ngpus=r["ngpus"], arch=r["arch"], dataset=r["dataset"],
                                   bateria=r["bateria"], run=r["run"], div=i, politica=pol,
                                   energia_kwh=(Ec[pe] + r["energia_fixa_j"]) / 3.6e6, epoca_parada=pe,
                                   aucB=m["aucB"][i, ck], spec95B=m["spec95B"][i, ck], sens95B=m["sens95B"][i, ck],
                                   spec85B=m["spec85B"][i, ck], sens85B=m["sens85B"][i, ck],
                                   alvo_em_B=bool(_alvo_em_B(m, alvo, r["dataset"], i, ck))))
    return linhas


def resumo_parada(linhas, chave=("abordagem",)):
    ref = {(l["bateria"], l["ngpus"], l["arch"], l["dataset"], l["abordagem"], l["run"], l["div"]): l
           for l in linhas if l["politica"] == "fixo200"}
    out = []
    for k, ls in sorted(_agrupa(linhas, chave + ("politica",)).items(), key=lambda x: (x[0][:-1], POLITICAS.index(x[0][-1]))):
        econ, dauc, dspec, alvoB = [], [], [], []
        for l in ls:
            b = ref[(l["bateria"], l["ngpus"], l["arch"], l["dataset"], l["abordagem"], l["run"], l["div"])]
            econ.append(1 - l["energia_kwh"] / b["energia_kwh"])
            dauc.append(l["aucB"] - b["aucB"])
            dspec.append(l["spec95B"] - b["spec95B"])
            alvoB.append(l["alvo_em_B"])
        out.append(dict(zip(chave + ("politica",), k), economia_energia=float(np.mean(econ)),
                        delta_aucB=float(np.mean(dauc)), delta_spec95B=float(np.mean(dspec)),
                        alvo_em_B=float(np.mean(alvoB)), epoca_parada=float(np.median([l["epoca_parada"] for l in ls]))))
    return out


# ---------------------------------------------------------- preco velocidade --
def preco_velocidade(etc, alvo=ANALISE):
    # energia e tempo nas MESMAS fronteiras (janelas de treino+validacao ate o alvo)
    ls = [l for l in etc if l["alvo"] == alvo and "etc_kwh" in l]
    g = _agrupa(ls, ("arch", "dataset", "abordagem", "ngpus"))
    med = {k: (np.median([l["etc_kwh"] for l in v]), np.median([l["tempo_alvo_min"] for l in v])) for k, v in g.items()}
    out = []
    for (arch, ds, ap, n), (e, t) in sorted(med.items()):
        if n == 1 or (arch, ds, ap, 1) not in med:
            continue
        e1, t1 = med[(arch, ds, ap, 1)]
        out.append(dict(arch=arch, dataset=ds, abordagem=ap, ngpus=n, energia_extra_pct=100 * (e / e1 - 1),
                        tempo_economizado_pct=100 * (1 - t / t1),
                        wh_por_min_economizado=(1000 * (e - e1) / (t1 - t)) if t1 > t else np.nan))
    return out
