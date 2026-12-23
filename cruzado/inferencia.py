#!/usr/bin/env python3
"""Generalizacao entre bases: cada modelo avaliado na base em que treinou e na outra.

Modelos (1 execucao por versao, receita e semente do run_0 da bateria, 1 GPU, GH200):
  treinados no DDR/EyePACS: v2/xai/pesos/<abordagem>_gh200.pt
  treinados no HCPA:        v2/cruzado/pesos/<abordagem>_hcpa_gh200.pt
Cada modelo gera escores na validacao e no teste das DUAS bases. O modelo e montado pelo
proprio motor (models_pt.build_model, argumentos da receita), com a mesma normalizacao e a
mesma precisao da avaliacao do motor (BF16 nas receitas BF16), sem compilacao.

  (no container, num no com GPU)  python3 /v2/cruzado/inferencia.py --cache /cc/dados
  (so as metricas, sem GPU)       python3 v2/cruzado/inferencia.py --so_metricas
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
V2 = AQUI.parent
for p in (V2 / "engine", V2 / "xai"):
    sys.path.insert(0, str(p))

VERSOES = ("pytorch_base", "pytorch_opt", "hybrid", "hybrid_opt", "retfound_green")
NOME = {"pytorch_base": "PT base", "pytorch_opt": "PT opt.", "hybrid": "CvT-13",
        "hybrid_opt": "CvT-13 opt.", "retfound_green": "RETFound-Green"}
BASES = {"hcpa": "all-tfrec-v2", "ddr": "ddr_eyepacs"}
ROTULO = {"hcpa": "HCPA", "ddr": "DDR/EyePACS"}
SAIDA = AQUI / "saida"


def pesos(ap, treino, arch="gh200"):
    return (V2 / "xai" / "pesos" / f"{ap}_{arch}.pt") if treino == "ddr" else \
           (AQUI / "pesos" / f"{ap}_hcpa_{arch}.pt")


def arq_escores(ap, treino, aval, pasta=None):
    return (pasta or SAIDA) / f"escores_{ap}_treino-{treino}_aval-{aval}.npz"


# --------------------------------------------------------------------------- inferencia (GPU)
def infere(args, treinos=tuple(BASES), pesos_fn=pesos, pasta=None):
    """treinos/pesos_fn/pasta: usados por inferencia_justo.py (mais bases de treino, outra pasta)."""
    import torch
    import comum as C
    from common import build_parser
    from data_cache import build_split, load_split
    from models_pt import NORM, build_model

    dev = torch.device("cuda")
    (pasta or SAIDA).mkdir(parents=True, exist_ok=True)
    for ap in args.abordagens:
        a = build_parser("pt").parse_args(["--approach", ap, "--data_dir", "-", "--results_dir", "-"]
                                          + C.args_da_abordagem(ap))
        lado = a.img_size
        for b in BASES.values():                      # so validacao e teste, no disco local do no
            for sp in ("val", "test"):
                build_split(f"{args.dados}/{b}", b, sp, lado, args.cache, log=print)
        mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) * 1.0 for v in NORM[a.model])
        bf16 = a.precision == "bf16"
        for treino in treinos:
            w = pesos_fn(ap, treino)
            if not w.exists():
                print(f"[cruzado] SEM PESOS: {w}", flush=True)
                continue
            m = build_model(a)
            ck = torch.load(w, map_location="cpu", weights_only=True)
            sd = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in ck["state_dict"].items()}
            m.load_state_dict(sd)
            m = m.to(dev).eval()
            for aval, b in BASES.items():
                out = {"epoca": int(ck.get("epoch", -1)), "lado": lado, "precisao": a.precision}
                for sp in ("val", "test"):
                    x, y, nomes = load_split(b, sp, lado, args.cache)
                    s = np.empty(len(y), dtype=np.float32)
                    with torch.no_grad():
                        for i in range(0, len(y), args.lote):
                            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + args.lote])).to(dev)
                            xb = (xb.permute(0, 3, 1, 2).float() / 255.0 - mean / 1.0) / std
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                                lg = m(xb)
                            s[i:i + len(xb)] = torch.sigmoid(lg.float().reshape(-1)).cpu().numpy()
                    out[f"{sp}_s"], out[f"{sp}_y"] = s, np.asarray(y, dtype=np.float32)
                np.savez(arq_escores(ap, treino, aval, pasta), **out)
                print(f"[cruzado] {ap} treino={treino} aval={aval} ok", flush=True)
            del m
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- metricas (CPU)
def no_limiar(y, s, thr):
    pos, neg = y == 1, y == 0
    sens = float((s[pos] >= thr).mean())
    espec = float((s[neg] < thr).mean())
    p = float(pos.mean())
    return sens, espec, 1000 * (1 - p) * (1 - espec), 1000 * p * (1 - sens)


def metricas_do_par(z, fo):
    """Metricas no TESTE da base de avaliacao (z). Limiar de 95% de sensibilidade fixado na
    validacao da base de TREINO (fo) e recalibrado na validacao da base de avaliacao (z).
    Unica implementacao: usada aqui e em inferencia_justo.py."""
    from common import roc_auc, threshold_at_sensitivity
    thr_o = threshold_at_sensitivity(fo["val_y"], fo["val_s"], 0.95)[0]
    thr_d = threshold_at_sensitivity(z["val_y"], z["val_s"], 0.95)[0]       # recalibrado no destino
    sens, esp, fp, fn = no_limiar(z["test_y"], z["test_s"], thr_o)
    _, esp_r, fp_r, _ = no_limiar(z["test_y"], z["test_s"], thr_d)
    return dict(auc=roc_auc(z["test_y"], z["test_s"]), sens=sens, espec=esp,
                fp_1000=fp, fn_1000=fn, espec_recal=esp_r, fp_1000_recal=fp_r,
                limiar_origem=float(thr_o), limiar_destino=float(thr_d))


def metricas():
    linhas = []
    for ap in VERSOES:
        for treino in BASES:
            for aval in BASES:
                f = arq_escores(ap, treino, aval)
                if not f.exists():
                    continue
                z = np.load(f)
                fo = np.load(arq_escores(ap, treino, treino))          # validacao da base de treino
                linhas.append(dict(abordagem=ap, treino=treino, aval=aval, epoca=int(z["epoca"]),
                                   **metricas_do_par(z, fo)))
    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / "metricas.json").write_text(json.dumps(linhas, indent=1))
    pct = lambda v: f"{100 * v:.1f}"                                            # noqa: E731
    out = ["# Generalizacao entre bases (1 execucao por versao, GH200, receita e semente do run_0)", "",
           "Teste da base de avaliacao. Limiar de 95% de sensibilidade fixado na VALIDACAO da base de "
           "TREINO (como o modelo seria implantado); 'recal.' = limiar refeito na validacao da base de "
           "avaliacao (so recalibra, sem retreinar). FP/FN por 1.000 imagens rastreadas.", "",
           "| versao | treino -> aval. | AUC (%) | sens. (%) | espec. (%) | FP/1000 | FN/1000 | espec. recal. (%) |",
           "|---|---|---|---|---|---|---|---|"]
    for l in linhas:
        out.append(f"| {NOME[l['abordagem']]} | {ROTULO[l['treino']]} -> {ROTULO[l['aval']]} | {pct(l['auc'])} | "
                   f"{pct(l['sens'])} | {pct(l['espec'])} | {l['fp_1000']:.0f} | {l['fn_1000']:.0f} | {pct(l['espec_recal'])} |")
    (SAIDA / "RESULTADO.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--abordagens", default=",".join(VERSOES))
    p.add_argument("--dados", default="/hcpa/data")
    p.add_argument("--cache", default="/cc/dados")
    p.add_argument("--lote", type=int, default=128)
    p.add_argument("--so_metricas", action="store_true")
    a = p.parse_args()
    a.abordagens = [x for x in a.abordagens.split(",") if x]
    if not a.so_metricas:
        infere(a)
    metricas()


if __name__ == "__main__":
    main()
