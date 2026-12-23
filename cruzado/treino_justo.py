#!/usr/bin/env python3
"""Comparacao justa entre bases: treinos que faltam para o teste cruzado com o MESMO numero de
imagens de treino nas duas bases, e com o TensorFlow incluido.

  * as 7 versoes no subconjunto de 9.350 imagens do treino do DDR/EyePACS (dataset
    ddr_eyepacs_9350, sorteado por v2/cruzado/subconjunto_ddr.py): mesmo tamanho do treino do
    HCPA -> 9.216 imagens e 96 passos por epoca, o mesmo total de atualizacoes;
  * tensorflow_base e tensorflow_opt no HCPA (as 5 versoes PyTorch ja treinadas por treino_hcpa.py).

Mesma receita, mesmo ambiente de job da bateria (bateria.AMBIENTE_JOB + submit_v2.sh + run_v2.srm),
semente do run_0, 1 GPU GH200 -- como treino_hcpa.py e v2/xai/treino_xai.py. Resultados em
v2/cruzado/treino/<abordagem>/<gpu>_1gpu_<dataset>/run_0; pesos do melhor estado em
v2/cruzado/pesos/<abordagem>_ddr9350_<arq>.(pt|npz) e <abordagem>_hcpa_<arq>.npz.

  python3 v2/cruzado/treino_justo.py [--arch gh200] [--so ddr9350|hcpa] [--abordagens a,b] [--dry]
  python3 v2/cruzado/treino_justo.py status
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

VERSOES = ("tensorflow_base", "tensorflow_opt", "pytorch_base", "pytorch_opt", "hybrid", "hybrid_opt",
           "retfound_green")
# treino -> (dataset, versoes)
TREINOS = {"ddr9350": ("ddr_eyepacs_9350", VERSOES),
           "hcpa": ("all-tfrec-v2", ("tensorflow_base", "tensorflow_opt"))}
PESOS = CRUZ / "pesos"


def framework(ap):
    return "tf" if ap.startswith("tensorflow") else "pt"


def arquivo_pesos(ap, treino, arch):
    return PESOS / f"{ap}_{treino}_{arch}.{'npz' if framework(ap) == 'tf' else 'pt'}"


def nome_job(ap, treino, arch):
    return f"cruzj_{arch}_{ap}_{treino}"


def submete(ap, treino, arch, dry):
    if framework(ap) == "tf" and "HCPA_WEIGHTS_OUT" not in (V2 / "engine" / "train_tf.py").read_text():
        raise SystemExit("motor TF nao salva pesos (HCPA_WEIGHTS_OUT): ver v2/xai/patch_tf.py")
    ds = TREINOS[treino][0]
    if not (B.PROJECT and Path(B.PROJECT, "data", ds).is_dir()):
        raise SystemExit(f"dataset ausente: data/{ds} (rode v2/cruzado/subconjunto_ddr.py)")
    PESOS.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HCPA_", "SD_"))}
    env.update(B.AMBIENTE_JOB, DATASET=ds, RUN_START="0", RUN_END="0", SEEDS_FILE=B.SEEDS,
               RESULTS_ROOT="cruzado/treino", JOB_NAME=nome_job(ap, treino, arch), TIME="03:00:00",
               HCPA_WEIGHTS_OUT=f"/v2/cruzado/pesos/{arquivo_pesos(ap, treino, arch).name}",
               SUBMIT="0" if dry else "1")
    if ds.startswith("ddr_eyepacs"):
        # submit_v2.sh so reconhece "ddr_eyepacs" pelo nome: a validacao e o teste do DDR/EyePACS
        # (41 mil imagens decodificadas no page cache) pedem a mesma memoria do DDR completo.
        env["SD_MEM_PER_CPU"] = {"gh200": "6000M", "h100": "8000M"}[arch]
    r = subprocess.run([str(V2 / "submit_v2.sh"), arch, "1", ap], capture_output=True, text=True,
                       env=env, cwd=str(B.PROJECT))
    return r.returncode, (r.stdout + r.stderr).strip()


def main():
    if sys.argv[1:2] == ["status"]:
        for f in sorted(PESOS.glob("*")):
            print(f"pesos: {f.name} ({f.stat().st_size / 1e6:.0f} MB)")
        for n, (i, t, p) in sorted(B.fila().items()):
            if n.startswith("cruzj_"):
                print(f"fila: {n} {i} {t} {p}")
        return
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="gh200", choices=sorted(B.ARCHS))
    p.add_argument("--so", choices=sorted(TREINOS), default="")
    p.add_argument("--abordagens", default="")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    filtro = {x for x in a.abordagens.split(",") if x}
    q = B.fila()
    for treino, (_, versoes) in TREINOS.items():
        if a.so and treino != a.so:
            continue
        for ap in versoes:
            if filtro and ap not in filtro:
                continue
            if arquivo_pesos(ap, treino, a.arch).exists():
                print(f"{ap}/{treino}: pesos ja existem; pulando")
                continue
            if nome_job(ap, treino, a.arch) in q:
                print(f"{ap}/{treino}: ja na fila ({q[nome_job(ap, treino, a.arch)][0]}); pulando")
                continue
            rc, out = submete(ap, treino, a.arch, a.dry)
            print(f"{ap}/{treino}: {'simulado' if a.dry else ('ok' if rc == 0 else 'ERRO')} -> "
                  f"{out.splitlines()[-1] if out else ''}")
            if rc != 0:
                sys.exit(rc)


if __name__ == "__main__":
    main()
