#!/usr/bin/env python3
"""Perguntas de sim/nao para o agendador (codigo de saida 0 = sim).

  python3 v2/xai/estado.py arq-pronta gh200       # B3 (e tudo antes) desta arquitetura terminou?
  python3 v2/xai/estado.py treino-pronto gh200 pytorch_base,hybrid   # pesos existem e nada xai_ na fila?
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baterias"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bateria as B                                           # noqa: E402
from treino_xai import arquivo_pesos, nome_job                # noqa: E402


def arq_pronta(arch):
    q, st = B.fila(), B.carrega()
    for c in B.celulas():
        if c["arch"] != arch:
            continue
        for b in c["blocos"]:
            if b["nome"] in q:
                return False
            if B.feitos(c, b["r0"], b["r1"]) < b["r1"] - b["r0"] + 1 and not st.get(b["chave"], {}).get("falha"):
                return False
    return True


def treino_pronto(arch, aps):
    q = B.fila()
    return all(arquivo_pesos(a, arch).exists() and nome_job(a, arch) not in q for a in aps)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "arq-pronta":
        sys.exit(0 if arq_pronta(sys.argv[2]) else 1)
    if cmd == "treino-pronto":
        sys.exit(0 if treino_pronto(sys.argv[2], sys.argv[3].split(",")) else 1)
    sys.exit(f"comando desconhecido: {cmd}")
