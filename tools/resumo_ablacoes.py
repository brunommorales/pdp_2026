#!/usr/bin/env python3
"""Resumo das ablacoes da v2 (GH200, HCPA).

  A. Precisao x compilacao (1 GPU), por framework e por CNN:
     base (FP32 eager) | so BF16 | so compilacao | opt (BF16 + compilacao)
  B. Custo da telemetria (amostragem NVML desligada), pytorch_opt 1 GPU
  C. Escala do LR em 6 GPUs: sqrt(N) x linear
  D. Reducao de tokens (hybrid_opt com e sem poda), 1 GPU

Referencias da InceptionV3 em 1 GPU (base/opt) vem da bateria B1 (media das execucoes
ja concluidas); as da EfficientNetV2-S vem dos testes de 10/11/2026.
    python3 v2/tools/resumo_ablacoes.py
"""
import csv
import glob
import json
import os
import statistics as st

V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(V2, "results")
B1 = os.path.join(V2, "bateria", "B1_1gpu")
G = "nvidia-gh200-120gb"


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def um_run(d):
    csvs = [p for p in glob.glob(os.path.join(d, "*.csv"))
            if not p.endswith(("thresholds.csv", "lr_steps.csv")) and "scores" not in p]
    if not csvs:
        return None
    rows = list(csv.DictReader(open(csvs[0])))
    ep = [r for r in rows if r["stage"] == "finetune"]
    fin = [r for r in rows if r["stage"] == "final_test"]
    if not ep or not fin:
        return None
    fin = fin[0]
    b = int(f(fin["best_epoch"]))
    e = [(f(r["train_energy_j"]) + f(r["val_energy_j"])) / 3.6e6 for r in ep]
    meta = {}
    if os.path.exists(os.path.join(d, "run_meta.json")):
        meta = json.load(open(os.path.join(d, "run_meta.json")))
    return dict(thr=st.median(f(r["train_throughput_img_s"]) for r in ep[1:] or ep),
                etr=sum(f(r["train_energy_j"]) for r in ep) / 3.6e6, erun=f(fin["run_energy_j"]) / 3.6e6,
                ebest=sum(e[:b + 1]), best=b, auc=f(fin["test_auc"]),
                vbest=max(f(r["val_auc"]) for r in ep), peak=meta.get("peak_lr", float("nan")),
                pw=st.median(f(r["train_avg_power_w"]) for r in ep[1:] or ep))


def cel(base):
    """Media das execucoes concluidas de uma celula (run_*)."""
    rs = [x for x in (um_run(d) for d in sorted(glob.glob(os.path.join(base, "run_*")))) if x]
    if not rs:
        return None
    out = {k: st.mean(r[k] for r in rs) for k in rs[0]}
    out["n"] = len(rs)
    out["auc_sd"] = st.stdev(r["auc"] for r in rs) if len(rs) > 1 else 0.0
    return out


def fmt(x, p=3):
    return "—" if x is None or x != x else f"{x:.{p}f}"


def linha(nome, c, ref=None):
    if c is None:
        print(f"| {nome} | pendente | | | | | | |")
        return
    sp = f"{c['thr'] / ref['thr']:.2f}×" if ref else "—"
    er = f"{c['etr'] / ref['etr']:.2f}×" if ref else "—"
    auc = f"{c['auc']:.4f}" + (f" ± {c['auc_sd']:.4f}" if c.get("n", 1) > 1 else "")
    print(f"| {nome} | {c.get('n', 1)} | {c['thr']:.0f} | {sp} | {c['etr']:.3f} | {er} | {auc} | {c['best']:.0f} |")


def secao_a():
    print("\n## A. Precisão × compilação (1 GPU, HCPA, GH200)\n")
    print("| configuração | n | img/s | speedup vs base | kWh treino | energia vs base | AUC teste | melhor época |")
    print("|---|---|---|---|---|---|---|---|")
    for fw, comp in (("pytorch", "Compile"), ("tensorflow", "XLA")):
        # EfficientNetV2-S (testes)
        base = cel(f"{R}/{fw}_base/{G}_1gpu_all-tfrec-v2")
        print(f"| **{fw} — EfficientNetV2-S (descartada)** | | | | | | | |")
        linha("base (FP32, eager)", base, base)
        linha("só BF16", cel(f"{R}/{fw}_opt/{G}_1gpu_all-tfrec-v2_ablaSem{comp}"), base)
        linha(f"só {comp.lower()} (FP32)", cel(f"{R}/{fw}_opt/{G}_1gpu_all-tfrec-v2_ablaSemBF16"), base)
        linha(f"opt (BF16 + {comp.lower()})", cel(f"{R}/{fw}_opt/{G}_1gpu_all-tfrec-v2"), base)
        # InceptionV3 (bateria + ablacoes)
        base = cel(f"{B1}/{fw}_base/{G}_1gpu_all-tfrec-v2")
        print(f"| **{fw} — InceptionV3 (bateria)** | | | | | | | |")
        linha("base (FP32, eager) [bateria]", base, base)
        linha("só BF16", cel(f"{R}/{fw}_opt/{G}_1gpu_all-tfrec-v2_ablaSem{comp}-incep"), base)
        linha(f"só {comp.lower()} (FP32)", cel(f"{R}/{fw}_opt/{G}_1gpu_all-tfrec-v2_ablaSemBF16-incep"), base)
        linha(f"opt (BF16 + {comp.lower()}) [bateria]", cel(f"{B1}/{fw}_opt/{G}_1gpu_all-tfrec-v2"), base)


def secao_b():
    print("\n## B. Custo da telemetria (pytorch_opt, 1 GPU)\n")
    print("| desenho | modelo | com amostragem: img/s | sem: img/s | Δ vazão | com: kWh treino | sem: kWh treino | Δ energia |")
    print("|---|---|---|---|---|---|---|---|")
    a = cel(f"{R}/pytorch_opt/{G}_1gpu_all-tfrec-v2")
    b = cel(f"{R}/pytorch_opt/{G}_1gpu_all-tfrec-v2_ablaSemTelemetria")
    if a and b:
        print(f"| NÃO pareado (nós diferentes) | EfficientNetV2-S | {a['thr']:.0f} | {b['thr']:.0f} | "
              f"{100 * (b['thr'] / a['thr'] - 1):+.1f}% | {a['etr']:.3f} | {b['etr']:.3f} | "
              f"{100 * (b['etr'] / a['etr'] - 1):+.1f}% |")
    on = f"{R}/pytorch_opt/{G}_1gpu_all-tfrec-v2_telemON-incep"
    off = f"{R}/pytorch_opt/{G}_1gpu_all-tfrec-v2_telemOFF-incep"
    pares = []
    for k in range(4):
        x, y = um_run(f"{on}/run_{k}"), um_run(f"{off}/run_{k}")
        if x and y:
            pares.append((x, y))
    if pares:
        t = st.mean(y["thr"] / x["thr"] - 1 for x, y in pares) * 100
        e = st.mean(y["etr"] / x["etr"] - 1 for x, y in pares) * 100
        print(f"| pareado, mesma GPU ({len(pares)} pares) | InceptionV3 | {st.mean(x['thr'] for x, _ in pares):.0f} | "
              f"{st.mean(y['thr'] for _, y in pares):.0f} | {t:+.1f}% | {st.mean(x['etr'] for x, _ in pares):.3f} | "
              f"{st.mean(y['etr'] for _, y in pares):.3f} | {e:+.1f}% |")
    else:
        print("| pareado, mesma GPU | InceptionV3 | pendente | | | | | |")


def secao_c():
    print("\n## C. Escala do LR em 6 GPUs: √N × linear\n")
    print("| modelo | regra | LR de pico | AUC teste | AUC val (melhor) | melhor época | kWh até o melhor |")
    print("|---|---|---|---|---|---|---|")
    for nome, sq, li in (
            ("CvT-13 (hybrid_opt)", f"{R}/hybrid_opt/{G}_6gpu_all-tfrec-v2",
             f"{R}/hybrid_opt/{G}_6gpu_all-tfrec-v2_lrlinear"),
            ("InceptionV3 (pytorch_opt)", f"{R}/pytorch_opt/{G}_6gpu_all-tfrec-v2_incep",
             f"{R}/pytorch_opt/{G}_6gpu_all-tfrec-v2_lrlinear")):
        for regra, d in (("√N", sq), ("linear", li)):
            c = cel(d)
            if c:
                print(f"| {nome} | {regra} | {c['peak']:.2e} | {c['auc']:.4f} | {c['vbest']:.4f} | {c['best']:.0f} | {c['ebest']:.3f} |")
            else:
                print(f"| {nome} | {regra} | pendente | | | | |")


def secao_d():
    print("\n## D. Redução de tokens (hybrid_opt, 1 GPU)\n")
    print("| configuração | img/s | kWh treino | AUC teste | AUC val (melhor) | melhor época | kWh até o melhor |")
    print("|---|---|---|---|---|---|---|")
    for nome, d in (("com poda (3 × 0,7)", f"{R}/hybrid_opt/{G}_1gpu_all-tfrec-v2"),
                    ("sem poda", f"{R}/hybrid_opt/{G}_1gpu_all-tfrec-v2_semTR")):
        c = cel(d)
        if c:
            print(f"| {nome} | {c['thr']:.0f} | {c['etr']:.3f} | {c['auc']:.4f} | {c['vbest']:.4f} | {c['best']:.0f} | {c['ebest']:.3f} |")


if __name__ == "__main__":
    secao_a(); secao_b(); secao_c(); secao_d()
