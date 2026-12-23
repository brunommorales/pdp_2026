#!/usr/bin/env python3
"""Retreina UMA execucao por versao no DDR, 1 GPU, salvando os pesos do melhor estado.

A bateria nao guarda pesos; a explicabilidade precisa deles. Mesmo ambiente de job e mesma
receita da bateria (bateria.AMBIENTE_JOB + submit_v2.sh + run_v2.srm), semente do run_0
(v2/baterias/sementes.txt): o modelo reproduz o run_0 da B1 a menos do nao determinismo da GPU.
Resultados em v2/xai/treino/, pesos em v2/xai/pesos/<abordagem>_<arq>.pt|.npz.

  python3 v2/xai/treino_xai.py --arch gh200 --abordagens pytorch_base,pytorch_opt [--dry]
  python3 v2/xai/treino_xai.py status
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

XAI = Path(__file__).resolve().parent
V2 = XAI.parent
sys.path.insert(0, str(V2 / "baterias"))
import bateria as B                                           # noqa: E402

PESOS = XAI / "pesos"
HORAS = {"pytorch_base": 7, "pytorch_opt": 4, "tensorflow_base": 7, "tensorflow_opt": 4, "hybrid": 9,
         "hybrid_opt": 5, "retfound_green": 8}               # ~2x o medido na B1 (DDR, 1 GPU)


def framework(ap):
    return "tf" if ap.startswith("tensorflow") else "pt"


def arquivo_pesos(ap, arch):
    return PESOS / f"{ap}_{arch}.{'npz' if framework(ap) == 'tf' else 'pt'}"


def nome_job(ap, arch):
    return f"xai_{arch}_{ap}"


def submete(ap, arch, dry):
    if framework(ap) == "tf" and "HCPA_WEIGHTS_OUT" not in (V2 / "engine" / "train_tf.py").read_text():
        raise SystemExit("motor TF ainda nao salva pesos: rode v2/xai/patch_tf.py --aplica (so depois da bateria)")
    PESOS.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HCPA_", "SD_"))}
    env.update(B.AMBIENTE_JOB, DATASET="ddr_eyepacs", RUN_START="0", RUN_END="0", SEEDS_FILE=B.SEEDS,
               RESULTS_ROOT="xai/treino", JOB_NAME=nome_job(ap, arch), TIME=f"{HORAS[ap]:02d}:00:00",
               HCPA_WEIGHTS_OUT=f"/v2/xai/pesos/{arquivo_pesos(ap, arch).name}", SUBMIT="0" if dry else "1")
    r = subprocess.run([str(V2 / "submit_v2.sh"), arch, "1", ap], capture_output=True, text=True,
                       env=env, cwd=str(B.PROJECT))
    return r.returncode, (r.stdout + r.stderr).strip()


def main():
    if sys.argv[1:2] == ["status"]:
        q = B.fila()
        for f in sorted(PESOS.glob("*")):
            print(f"pesos: {f.name} ({f.stat().st_size / 1e6:.0f} MB)")
        for n, (i, t, p) in sorted(q.items()):
            if n.startswith("xai_"):
                print(f"fila: {n} {i} {t} {p}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(B.ARCHS))
    ap.add_argument("--abordagens", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    q = B.fila()
    for x in a.abordagens.split(","):
        if arquivo_pesos(x, a.arch).exists():
            print(f"{x}: pesos ja existem ({arquivo_pesos(x, a.arch).name}); pulando")
            continue
        if nome_job(x, a.arch) in q:
            print(f"{x}: ja na fila ({q[nome_job(x, a.arch)][0]}); pulando")
            continue
        rc, out = submete(x, a.arch, a.dry)
        print(f"{x}: {'simulado' if a.dry else ('ok' if rc == 0 else 'ERRO')} -> {out.splitlines()[-1] if out else ''}")
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
