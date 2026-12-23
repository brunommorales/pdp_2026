#!/usr/bin/env python3
"""Resumo dos testes da bateria v2 (1 e N GPUs), por abordagem.

    python3 v2/tools/resumo_testes.py [--gpu nvidia-gh200-120gb] [--dataset all-tfrec-v2] [--scales 1,6]

Para cada celula: vazao em regime (mediana das epocas >= 1), tempo de treino,
energia (janelas de treino, validacao, teste e execucao inteira), potencia
ociosa, melhor epoca, energia ate o melhor estado, AUC de teste, sens/espec no
limiar de 95% fixado na VALIDACAO, passos nao finitos. Depois, speedup e
eficiencia entre escalas e a ablacao da reducao de tokens.
"""
import argparse
import csv
import glob
import json
import os
import statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
APPS = ["pytorch_base", "pytorch_opt", "tensorflow_base", "tensorflow_opt", "hybrid", "hybrid_opt",
        "retfound_green"]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(app, tag):
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, app, tag, "run_*"))):
        csvs = [p for p in glob.glob(os.path.join(d, "*.csv"))
                if not p.endswith(("thresholds.csv", "lr_steps.csv")) and "scores" not in p]
        if not csvs:
            continue
        rows = list(csv.DictReader(open(csvs[0])))
        ep = [r for r in rows if r["stage"] == "finetune"]
        fin = [r for r in rows if r["stage"] == "final_test"]
        if not ep or not fin:
            continue
        fin = fin[0]
        meta = json.load(open(os.path.join(d, "run_meta.json"))) if os.path.exists(os.path.join(d, "run_meta.json")) else {}
        best = int(f(fin["best_epoch"]))
        e_tr = [f(r["train_energy_j"]) for r in ep]
        e_va = [f(r["val_energy_j"]) for r in ep]
        out.append(dict(
            run=os.path.basename(d), epochs=len(ep),
            thr=st.median(f(r["train_throughput_img_s"]) for r in ep[1:] or ep),
            t_train=f(fin["total_train_time_s"]), t_win_tr=sum(f(r["train_elapsed_s"]) for r in ep),
            e_train_kwh=sum(e_tr) / 3.6e6, e_val_kwh=sum(e_va) / 3.6e6,
            e_test_kwh=f(fin["test_energy_j"]) / 3.6e6, e_run_kwh=f(fin["run_energy_j"]) / 3.6e6,
            e_to_best_kwh=(sum(e_tr[:best + 1]) + sum(e_va[:best + 1])) / 3.6e6,
            p_train=st.median(f(r["train_avg_power_w"]) for r in ep[1:] or ep),
            idle_w=f(fin["idle_power_w"]), gpus=int(f(fin["energy_gpus_counted"])),
            best_epoch=best, best_val=max(f(r["val_auc"]) for r in ep),
            test_auc=f(fin["test_auc"]), sens_vt=f(fin["test_sens_at_valthr"]),
            spec_vt=f(fin["test_spec_at_valthr"]), spec95_oracle=f(fin["test_spec_at_sens95"]),
            nonfinite=sum(int(f(r["train_nonfinite_steps"])) for r in ep),
            gn=st.median(f(r.get("train_grad_norm_mean")) for r in ep),
            peak_lr=meta.get("peak_lr"), warmup_s=meta.get("warmup_s"), mem_gb=max(f(r["train_gpu_mem_peak_mb"]) for r in ep) / 1024,
            util=st.median(f(r["train_gpu_util_pct"]) for r in ep[1:] or ep)))
    return out


def fmt(v, p=3):
    if isinstance(v, float):
        return "—" if v != v else f"{v:.{p}f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="nvidia-gh200-120gb")
    ap.add_argument("--dataset", default="all-tfrec-v2")
    ap.add_argument("--scales", default="1,6")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    scales = [int(s) for s in a.scales.split(",")]
    cols = ["thr", "t_train", "e_train_kwh", "e_run_kwh", "e_to_best_kwh", "p_train", "idle_w", "util",
            "mem_gb", "best_epoch", "best_val", "test_auc", "sens_vt", "spec_vt", "nonfinite", "peak_lr"]
    allrows = []
    for n in scales:
        print(f"\n### {n} GPU(s) — {a.gpu} — {a.dataset}\n")
        print("| abordagem | " + " | ".join(cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for app in APPS + ["hybrid_opt:semTR"]:
            name, suf = (app.split(":") + [""])[:2]
            tag = f"{a.gpu}_{n}gpu_{a.dataset}" + (f"_{suf}" if suf else "")
            runs = load(name, tag)
            if not runs:
                continue
            r = runs[0]
            r.update(approach=app, ngpus=n)
            allrows.append(r)
            prec = {"thr": 0, "t_train": 0, "p_train": 0, "idle_w": 0, "util": 0, "mem_gb": 1,
                    "best_val": 4, "test_auc": 4, "sens_vt": 3, "spec_vt": 3}
            print(f"| {app} | " + " | ".join(fmt(r[c], prec.get(c, 4)) if not isinstance(r[c], int)
                                                 else str(r[c]) for c in cols) + " |")
    if len(scales) > 1:
        b, m = scales[0], scales[-1]
        print(f"\n### Escala {b} -> {m} GPUs\n")
        print("| abordagem | speedup | eficiência | energia treino (x) | energia exec. (x) | ΔAUC teste |")
        print("|---|---|---|---|---|---|")
        for app in APPS:
            r1 = [r for r in allrows if r["approach"] == app and r["ngpus"] == b]
            rn = [r for r in allrows if r["approach"] == app and r["ngpus"] == m]
            if r1 and rn:
                r1, rn = r1[0], rn[0]
                sp = rn["thr"] / r1["thr"]
                print(f"| {app} | {sp:.2f} | {sp / (m / b):.2f} | {rn['e_train_kwh'] / r1['e_train_kwh']:.2f} | "
                      f"{rn['e_run_kwh'] / r1['e_run_kwh']:.2f} | {rn['test_auc'] - r1['test_auc']:+.4f} |")
    if a.csv and allrows:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(allrows[0].keys()))
            w.writeheader(); w.writerows(allrows)
        print(f"\n[csv] {a.csv}")


if __name__ == "__main__":
    main()
