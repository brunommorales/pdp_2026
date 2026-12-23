#!/usr/bin/env python3
"""Retreina UMA execucao por versao no HCPA (all-tfrec-v2), 1 GPU, salvando os pesos do melhor estado.

Contraparte de v2/xai/treino_xai.py (que treinou as mesmas versoes no DDR/EyePACS): mesma receita,
mesmo ambiente de job da bateria e semente do run_0, para o teste de generalizacao entre bases
(v2/cruzado/inferencia.py). Pesos em v2/cruzado/pesos/<abordagem>_hcpa_<arq>.pt.

  python3 v2/cruzado/treino_hcpa.py --arch gh200 [--abordagens a,b] [--dry]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

CRUZ = Path(__file__).resolve().parent
V2 = CRUZ.parent
sys.path.insert(0, str(V2 / "baterias"))
import bateria as B                                           # noqa: E402

VERSOES = ("pytorch_base", "pytorch_opt", "hybrid", "hybrid_opt", "retfound_green")


def submete(ap, arch, dry):
    (CRUZ / "pesos").mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HCPA_", "SD_"))}
    env.update(B.AMBIENTE_JOB, DATASET="all-tfrec-v2", RUN_START="0", RUN_END="0", SEEDS_FILE=B.SEEDS,
               RESULTS_ROOT="cruzado/treino", JOB_NAME=f"cruz_{arch}_{ap}", TIME="03:00:00",
               HCPA_WEIGHTS_OUT=f"/v2/cruzado/pesos/{ap}_hcpa_{arch}.pt", SUBMIT="0" if dry else "1")
    r = subprocess.run([str(V2 / "submit_v2.sh"), arch, "1", ap], capture_output=True, text=True,
                       env=env, cwd=str(B.PROJECT))
    return r.returncode, (r.stdout + r.stderr).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="gh200")
    p.add_argument("--abordagens", default=",".join(VERSOES))
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    for ap in [x for x in a.abordagens.split(",") if x]:
        rc, out = submete(ap, a.arch, a.dry)
        print(f"{ap}: rc={rc}\n{out}\n")


if __name__ == "__main__":
    main()
