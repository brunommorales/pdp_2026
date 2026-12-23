"""Carga das execucoes da bateria v2 e metricas clinicas por epoca.

ENQUADRAMENTO: "quanta energia custa chegar a um classificador clinicamente util, e qual
decisao mais reduz esse custo". Toda execucao grava energia por epoca (treino + validacao,
contador de hardware da GPU) nas 200 epocas, a energia da execucao inteira e os escores
de validacao de TODAS as epocas -- e isso que permite medir "ate o alvo" sem rodar nada.

VALIDACAO DIVIDIDA (A/B). Decidir e medir com os mesmos dados enviesa o resultado: se a
epoca em que "o alvo foi atingido" e escolhida olhando a validacao inteira, a qualidade
medida ali e otimista. Por isso a validacao e dividida em duas metades estratificadas:
    A = DECISAO   (o alvo foi atingido? qual limiar? quando parar?)
    B = AVALIACAO (qualidade clinica no ponto escolhido, com o limiar fixado em A)
K divisoes diferentes (sementes fixas) e o resultado e agregado entre elas. A mesma
divisao vale para todas as execucoes de um dataset (a ordem da validacao e a do cache).

ALVOS CLINICOS (avaliados em A, epoca a epoca):
  idx      existe limiar com sensibilidade >= 85% e especificidade >= 82,5%
           (desfechos pre-especificados do ensaio pivotal do IDx-DR; Abramoff et al.,
           npj Digital Medicine 2018)
  rast95   especificidade >= S com sensibilidade >= 95% (ponto de rastreio; S configuravel)
  aucXX    AUC >= XX (referencia, nao clinico)
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import re

import numpy as np
from scipy.stats import rankdata

V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(V2, "analise", "cache")
K_DIVISOES = 5
SEMENTE_DIVISAO = 2026

FAMILIA = {"pytorch_base": "CNN", "pytorch_opt": "CNN", "tensorflow_base": "CNN", "tensorflow_opt": "CNN",
           "hybrid": "Hibrido", "hybrid_opt": "Hibrido", "retfound_green": "Fundacao"}
FRAMEWORK = {a: ("TF" if a.startswith("tensorflow") else "PT") for a in FAMILIA}
EXECUCAO = {"pytorch_base": "base", "tensorflow_base": "base", "hybrid": "base",
            "pytorch_opt": "opt", "tensorflow_opt": "opt", "hybrid_opt": "opt",
            "retfound_green": "bf16"}
ARCH = {"nvidia-gh200-120gb": "GH200", "nvidia-h100-80gb-hbm3": "H100"}
DS = {"all-tfrec-v2": "HCPA", "ddr_eyepacs": "DDR"}
SENS_ALVOS = (0.85, 0.95)


# ------------------------------------------------------------------ descoberta --
def descobrir(raiz, sufixo_ok=("",)):
    """Execucoes COMPLETAS (linha final_test) sob raiz/.../<abordagem>/<gpu>_<N>gpu_<ds>[_suf]/run_k."""
    padrao = re.compile(r"^(nvidia-[a-z0-9-]+?)_(\d+)gpu_(all-tfrec-v2|ddr_eyepacs)(?:_(.*))?$")
    out = []
    for d in sorted(glob.glob(os.path.join(raiz, "**", "run_*"), recursive=True)):
        cel, ap = os.path.basename(os.path.dirname(d)), os.path.basename(os.path.dirname(os.path.dirname(d)))
        m = padrao.match(cel)
        if not m or ap not in FAMILIA:
            continue
        gpu, n, ds, suf = m.group(1), int(m.group(2)), m.group(3), m.group(4) or ""
        if suf not in sufixo_ok or gpu not in ARCH:
            continue
        csvp = [p for p in glob.glob(os.path.join(d, "*.csv"))
                if not p.endswith(("thresholds.csv", "lr_steps.csv")) and "scores" not in os.path.basename(p)]
        if not csvp or not os.path.exists(os.path.join(d, "val_scores_by_epoch.npy")):
            continue
        txt = open(csvp[0]).read()
        if ",final_test," not in txt:
            continue
        seed = None
        a = os.path.join(d, "args.txt")
        if os.path.exists(a):
            s = re.search(r"--seed (\d+)", open(a).read())
            seed = int(s.group(1)) if s else None
        bat = next((p for p in d.split(os.sep) if re.match(r"^B\d_", p)), "teste")
        out.append(dict(dir=d, csv=csvp[0], abordagem=ap, familia=FAMILIA[ap], framework=FRAMEWORK[ap],
                        execucao=EXECUCAO[ap], arch=ARCH[gpu], ngpus=n, dataset=DS[ds],
                        run=int(os.path.basename(d).split("_")[1]), seed=seed, bateria=bat))
    return out


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def carregar_csv(r):
    rows = list(csv.DictReader(open(r["csv"])))
    ep = [x for x in rows if x["stage"] == "finetune"]
    fin = [x for x in rows if x["stage"] == "final_test"][0]
    E = np.array([_f(x["train_energy_j"]) + _f(x["val_energy_j"]) for x in ep])
    T = np.array([_f(x["train_elapsed_s"]) + _f(x["val_elapsed_s"]) for x in ep])
    run_e, test_e = _f(fin["run_energy_j"]), _f(fin["test_energy_j"])
    fixo = max(0.0, run_e - np.nansum(E) - (test_e if test_e == test_e else 0.0))
    # Fronteira coerente (15/11/2026): a energia fora das janelas cobre a partida (carga dos dados,
    # montagem, aquecimento da compilacao), a sonda de potencia ociosa (instrumentacao, 10 s), os
    # intervalos entre epocas (metricas, registro) e o teste. Separa-se cada parte: a sonda sai da
    # conta; a energia fora das janelas e repartida entre partida e intervalos pela duracao; o
    # intervalo de cada epoca entra na propria epoca (E_ep/T_ep), e "energia_fixa_j" passa a ser so
    # a partida. Assim tempo e energia ate o alvo cobrem o mesmo trecho da execucao.
    tempo_fixo, sonda_j = float("nan"), 0.0
    meta_p = os.path.join(r["dir"], "run_meta.json")
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        n_ep = len(E)
        laco = _f(meta.get("total_train_time_s"))
        idle_s = _f((meta.get("args") or {}).get("idle_seconds", 10.0))
        idle_w = _f(meta.get("idle_power_w"))
        partida = sum(_f(meta.get(k, 0.0)) for k in ("data_load_s", "build_s", "warmup_s"))
        test_t = _f(fin.get("test_elapsed_s"))
        run_t = _f(fin.get("run_elapsed_s"))
        if all(v == v for v in (laco, idle_s, idle_w, partida, run_t)) and n_ep:
            sonda_j = idle_w * idle_s
            gap_t = max(0.0, laco - np.nansum(T))
            fora_t = max(1e-9, run_t - np.nansum(T) - idle_s - (test_t if test_t == test_t else 0.0))
            fora_e = max(0.0, fixo - sonda_j)
            p_fora = fora_e / fora_t
            T = T + gap_t / n_ep
            E = E + p_fora * gap_t / n_ep
            fixo = p_fora * partida
            tempo_fixo = partida
    r.update(E_ep=E, T_ep=T, E_treino=np.array([_f(x["train_energy_j"]) for x in ep]),
             tempo_fixo_s=tempo_fixo, sonda_j=sonda_j,
             val_auc_log=np.array([_f(x["val_auc"]) for x in ep]), run_energy_j=run_e,
             test_energy_j=test_e, energia_fixa_j=fixo, test_auc=_f(fin["test_auc"]),
             test_sens_vt=_f(fin.get("test_sens_at_valthr")), test_spec_vt=_f(fin.get("test_spec_at_valthr")),
             best_epoch=int(_f(fin["best_epoch"])), idle_w=_f(fin.get("idle_power_w")),
             throughput=float(np.nanmedian([_f(x["train_throughput_img_s"]) for x in ep[1:]] or [np.nan])))
    return r


# ------------------------------------------------------- metricas por epoca --
def divisoes(y, k=K_DIVISOES, semente=SEMENTE_DIVISAO):
    """K pares (A, B) de metades estratificadas da validacao."""
    y = np.asarray(y).astype(int)
    out = []
    for i in range(k):
        rng = np.random.default_rng([semente, i])
        A = []
        for c in (0, 1):
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            A += list(idx[: len(idx) // 2])
        A = np.sort(np.array(A))
        B = np.setdiff1d(np.arange(len(y)), A)
        out.append((A, B))
    return out


def _metricas_metade(S, y):
    """Por epoca (linhas de S): AUC, e para cada sensibilidade-alvo o limiar e a especificidade."""
    y = y.astype(bool)
    P, N = y.sum(), (~y).sum()
    rk = rankdata(S, axis=1)                         # empates com rank medio
    auc = (rk[:, y].sum(1) - P * (P + 1) / 2) / (P * N)
    ordem = np.argsort(-S, axis=1, kind="stable")
    ys = y[ordem]
    tpr = np.cumsum(ys, 1) / P
    fpr = np.cumsum(~ys, 1) / N
    Ss = np.take_along_axis(S, ordem, 1)
    res = {"auc": auc}
    for t in SENS_ALVOS:
        k = np.argmax(tpr >= t - 1e-12, axis=1)      # 1o ponto com sens >= t
        thr = Ss[np.arange(len(S)), k]
        res[f"thr{int(t * 100)}"] = thr
        # especificidade aplicando o limiar a TODOS os escores (empates no limiar contam como positivos),
        # a mesma regra de _aplica_limiar na metade B; a posicao na ordenacao subestimava os falsos positivos
        res[f"spec{int(t * 100)}"] = 1.0 - (S[:, ~y] >= thr[:, None]).mean(1)
    return res


def _aplica_limiar(S, y, thr):
    y = y.astype(bool)
    pred = S >= thr[:, None]
    return pred[:, y].mean(1), (~pred[:, ~y]).mean(1)


def metricas_clinicas(r, k=K_DIVISOES):
    """Dicionario de arrays [k, epocas] com metricas em A (decisao) e B (avaliacao). Usa cache."""
    vs = os.path.join(r["dir"], "val_scores_by_epoch.npy")
    vl = os.path.join(r["dir"], "val_labels.npy")
    chave = hashlib.sha1(f"v2-limiar|{r['dir']}|{os.path.getmtime(vs)}|{k}".encode()).hexdigest()[:20]
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, chave + ".npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return {n: z[n] for n in z.files}
    S = np.load(vs).astype(np.float64)
    y = np.load(vl).astype(int)
    S = S[: len(r["E_ep"])]
    out = {}
    for i, (A, B) in enumerate(divisoes(y, k)):
        ma = _metricas_metade(S[:, A], y[A])
        mb = _metricas_metade(S[:, B], y[B])
        linha = {"aucA": ma["auc"], "aucB": mb["auc"]}
        for t in SENS_ALVOS:
            tt = int(t * 100)
            sb, eb = _aplica_limiar(S[:, B], y[B], ma[f"thr{tt}"])
            linha.update({f"spec{tt}A": ma[f"spec{tt}"], f"sens{tt}B": sb, f"spec{tt}B": eb})
        for n, v in linha.items():
            out.setdefault(n, []).append(v)
    out = {n: np.stack(v) for n, v in out.items()}
    np.savez_compressed(cp, **out)
    return out


# ALVOS PRE-ESPECIFICADOS em 10/11/2026, com os testes de 10/11 (GH200, HCPA, 1 execucao
# por celula) e ANTES de qualquer resultado da bateria:
#   - idx (IDx-DR) e atingido ja na epoca 1-5 por todos, com espec@95 de so 0,47-0,70 em B:
#     nao discrimina e parar ali custa caro clinicamente -> so referencia (minimo regulatorio);
#   - espec >= 0,90 a sens 95% so o RETFound atinge sempre -> referencia de "excelencia";
#   - espec >= 0,85 a sens 95% e atingivel por todas as abordagens (melhor possivel 0,88-0,93)
#     e separa as abordagens (epoca 5 a 70) -> ALVO PRINCIPAL.
#   - rast95rel_0.97: 97% da melhor especificidade TIPICA do dataset (mediana, entre as
#     execucoes de 1 GPU, da melhor espec@95 em A) -- para datasets com outro patamar (DDR).
ALVOS = ["rast95_0.85", "rast95rel_0.97", "idx", "rast95_0.90", "auc0.97"]
ALVO_PRINCIPAL = "rast95_0.85"
# DECISAO DO USUARIO (11/11/2026), apos as primeiras celulas DDR completas (B1, 1 GPU):
# o alvo principal NAO muda e continua sendo reportado nos dois datasets, mas no DDR nenhuma
# abordagem o atinge (melhor espec@95 ~0,72, RETFound). As analises de ENERGIA ATE O ALVO
# (secoes 1-6) usam entao, no DDR, a referencia relativa pre-registrada rast95rel_0.97.
ALVO_POR_DATASET = {"HCPA": "rast95_0.85", "DDR": "rast95rel_0.97"}
ALVO_POR_DATASET.update({longo: ALVO_POR_DATASET[curto] for longo, curto in DS.items()})
ANALISE = "analise"        # pseudo-alvo das analises de energia: ALVO_POR_DATASET[dataset]
REF_SPEC95 = {}
REF_N = {}                 # execucoes usadas na referencia (provisoria ate a B1 completa)


def calcula_referencias(runs):
    """Melhor espec@95 tipica por dataset (mediana entre execucoes de 1 GPU) -> REF_SPEC95."""
    REF_SPEC95.clear()
    REF_N.clear()
    por_ds = {}
    for r in runs:
        if r["ngpus"] == 1:
            por_ds.setdefault(r["dataset"], []).append(float(r["m"]["spec95A"].max(1).mean()))
    for ds, v in por_ds.items():
        REF_SPEC95[ds] = float(np.median(v))
        REF_N[ds] = len(v)
    return dict(REF_SPEC95)


def alvo_resolvido(alvo, dataset=None):
    """Nome do alvo real (resolve o pseudo-alvo ANALISE pelo dataset)."""
    return ALVO_POR_DATASET[dataset] if alvo == ANALISE else alvo


def alvo_metrica(alvo, dataset=None):
    """(chave da metrica em A, limiar) do alvo."""
    alvo = alvo_resolvido(alvo, dataset)
    if alvo == "idx":
        return "spec85A", 0.825
    if alvo.startswith("rast95rel_"):
        return "spec95A", float(alvo.split("_")[1]) * REF_SPEC95[dataset]
    if alvo.startswith("rast95_"):
        return "spec95A", float(alvo.split("_")[1])
    if alvo.startswith("auc"):
        return "aucA", float(alvo[3:])
    raise ValueError(alvo)


def alvo_atingido(m, alvo, dataset=None):
    """Mascara booleana [k, epocas]: o alvo foi atingido em A naquela epoca?"""
    chave, limiar = alvo_metrica(alvo, dataset)
    return m[chave] >= limiar


def carregar_tudo(raiz, sufixo_ok=("",)):
    runs = [carregar_csv(r) for r in descobrir(raiz, sufixo_ok)]
    for r in runs:
        r["m"] = metricas_clinicas(r)
    calcula_referencias(runs)
    return runs
