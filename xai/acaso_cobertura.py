"""Acaso exato da cobertura a orcamento fixo: fracao esperada das lesoes alcancadas por um mapa que
sinaliza, ao acaso e de modo uniforme, a fracao p das celulas da retina na grade comum (G x G).
Uma lesao que toca m celulas da retina e alcancada com probabilidade 1 - C(n-m, k)/C(n, k), com n
celulas de retina no olho e k = round(p n). Como muitas lesoes tocam mais de uma celula, o acaso fica
acima de p.

    v2/tools/incontainer.sh pt python3 /v2/xai/acaso_cobertura.py

Saida: v2/xai/saida/acaso_cobertura.json ({"p": acaso, ...}, lesoes, fracao com 2+ celulas), lida
por v2/dissertacao_fontes/gera_figuras.py (linha do acaso na figura de cobertura).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy.ndimage import label
from scipy.special import gammaln

import comum as C


def main():
    d = np.load(sorted(glob.glob(str(C.V2 / "xai" / "saida" / "mapas_*.npz")))[0])
    stems = [str(s) for s in d["stems"]]
    lnC = lambda n, k: gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)  # noqa: E731
    soma = {p: 0.0 for p in C.ORCAMENTOS}
    ms = []
    for s in stems:
        raw = C.imagem(s, C.EVAL)
        ret_c = C.para_grade(C.retina(raw).astype(np.float32)) > 0.5
        nret = int(ret_c.sum())
        uni, _ = C.mascaras(s, C.EVAL)
        rot, n = label(uni)
        for j in range(1, n + 1):
            m = int(((C.para_grade((rot == j).astype(np.float32)) > 0) & ret_c).sum())
            ms.append(m)
            for p in C.ORCAMENTOS:
                k = max(1, int(round(p * nret)))
                pr = 0.0 if m == 0 else (1.0 if nret - m < k else 1 - float(np.exp(lnC(nret - m, k) - lnC(nret, k))))
                soma[p] += pr
    ms = np.array(ms)
    out = dict(acaso={str(p): soma[p] / len(ms) for p in C.ORCAMENTOS}, n_olhos=len(stems), n_lesoes=int(len(ms)),
               frac_2mais=float((ms >= 2).mean()), frac_fora=float((ms == 0).mean()))
    caminho = C.V2 / "xai" / "saida" / "acaso_cobertura.json"
    json.dump(out, open(caminho, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("escrito", caminho)


if __name__ == "__main__":
    main()
