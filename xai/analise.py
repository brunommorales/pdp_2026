#!/usr/bin/env python3
"""Analise da explicabilidade v2: le os mapas_*.npz e escreve RELATORIO_XAI.md + figuras.

  python3 /v2/xai/analise.py [--entrada /v2/xai/saida] [--saida /v2/xai/saida]

1. Cobertura de lesoes a orcamento fixo de atencao (metodo da analise antiga, explain/
   detection.py): grade comum 16x16 em 512 px; a um orcamento p (fracao das celulas da retina
   mais salientes) mede-se a fracao das LESOES (componentes conexas das mascaras dos
   especialistas) com ao menos uma celula sinalizada, no total e por tipo. Acaso = p.
2. Massa do mapa dentro da lesao e "pointing game" (pico do mapa cai na lesao dilatada).
3. Oclusao causal: queda da probabilidade ao apagar TODAS as lesoes x apagar regiao-controle
   de mesma area (a mesma para todos os modelos), virada para negativo.
4. Base x otimizada (mesma rede, BF16 + compilacao): os mapas apontam para o mesmo lugar?
   Correlacao de Spearman e sobreposicao das 20% celulas mais salientes, por olho.
5. Figura de exemplos: imagem, anotacao do especialista e o mapa de cada versao.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C                                            # noqa: E402

ORDEM = ["pytorch_base", "pytorch_opt", "tensorflow_base", "tensorflow_opt", "hybrid", "hybrid_opt",
         "retfound_green"]
ROTULO = {"pytorch_base": "CNN PT base", "pytorch_opt": "CNN PT opt", "tensorflow_base": "CNN TF base",
          "tensorflow_opt": "CNN TF opt", "hybrid": "CvT-13", "hybrid_opt": "CvT-13 opt (TR)",
          "retfound_green": "RETFound"}
PARES = [("pytorch_base", "pytorch_opt"), ("tensorflow_base", "tensorflow_opt"), ("hybrid", "hybrid_opt"),
         ("pytorch_base", "tensorflow_base")]
CORES = {"EX": (1.0, 0.85, 0.0), "HE": (0.9, 0.1, 0.1), "MA": (0.2, 0.9, 0.2), "SE": (0.2, 0.6, 1.0)}


def carrega(entrada: Path):
    out = {}
    for f in sorted(glob.glob(str(entrada / "mapas_*.npz"))):
        d = dict(np.load(f, allow_pickle=False))
        ap = str(d["abordagem"])
        out.setdefault(ap, d)                     # uma arquitetura por abordagem
        metodos = {"gradcam": d["gradcam"]}
        if "rollout" in d:
            metodos["rollout"] = d["rollout"]
        out[ap]["_metodos"] = metodos
    return out


def mapa_principal(d):
    """Atribuicao usada na comparacao: Grad-CAM (todas); RETFound tambem tem rollout."""
    return d["_metodos"]["gradcam"]


def _rank(v):
    o = np.argsort(v)
    r = np.empty_like(o, dtype=np.float64)
    r[o] = np.arange(len(v))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default="/v2/xai/saida")
    ap.add_argument("--saida", default="")
    a = ap.parse_args()
    ent = Path(a.entrada)
    sai = Path(a.saida) if a.saida else ent
    sai.mkdir(parents=True, exist_ok=True)
    from scipy.ndimage import binary_dilation, label
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M = carrega(ent)
    aps = [x for x in ORDEM if x in M] + [x for x in M if x not in ORDEM]
    if not aps:
        raise SystemExit(f"nenhum mapas_*.npz em {ent}")
    stems = [str(s) for s in M[aps[0]]["stems"]]
    for x in aps:
        if [str(s) for s in M[x]["stems"]] != stems:
            raise SystemExit(f"{x}: conjunto de olhos diferente")
    metodos = [(x, "gradcam") for x in aps] + [(x, "rollout") for x in aps if "rollout" in M[x]["_metodos"]]

    # ---------------------------------------------------- 1-2: cobertura de lesoes
    cob = {m: {p: [0, 0] for p in C.ORCAMENTOS} for m in metodos}
    cob_t = {m: {t: [0, 0] for t in C.TIPOS} for m in metodos}            # @ 20%
    massa = {m: [] for m in metodos}
    ponto = {m: [] for m in metodos}
    grades = {m: [] for m in metodos}
    n_les = 0
    for i, s in enumerate(stems):
        raw = C.imagem(s, C.EVAL)
        ret_c = C.para_grade(C.retina(raw).astype(np.float32)) > 0.5
        nret = int(ret_c.sum())
        uni, por = C.mascaras(s, C.EVAL)
        rot, n = label(uni)
        n_les += n
        inst = [(C.para_grade((rot == k).astype(np.float32)) > 0) & ret_c for k in range(1, n + 1)]
        tipo_inst = {t: [((C.para_grade(((rot == k) & por[t]).astype(np.float32)) > 0) & ret_c)
                         for k in range(1, n + 1) if (por[t] & (rot == k)).any()] for t in C.TIPOS}
        uni_d = binary_dilation(uni, iterations=8)
        for m in metodos:
            x, met = m
            up = C.amplia(M[x]["_metodos"][met][i])
            g = C.para_grade(up)
            grades[m].append(g)
            massa[m].append(float(up[uni].sum() / (up.sum() + 1e-8)))
            ponto[m].append(float(uni_d[np.unravel_index(int(np.argmax(up)), up.shape)]))
            ordem = np.argsort(np.where(ret_c, g, -np.inf), axis=None)[::-1]
            for p in C.ORCAMENTOS:
                k = max(1, int(round(p * nret)))
                f = np.zeros(C.G * C.G, bool)
                f[ordem[:k]] = True
                f = f.reshape(C.G, C.G) & ret_c
                cob[m][p][0] += sum(1 for c in inst if (c & f).any())
                cob[m][p][1] += n
                if p == 0.20:
                    for t in C.TIPOS:
                        cob_t[m][t][0] += sum(1 for c in tipo_inst[t] if (c & f).any())
                        cob_t[m][t][1] += len(tipo_inst[t])
    rec = lambda v: v[0] / v[1] if v[1] else float("nan")        # noqa: E731
    nome = lambda m: ROTULO.get(m[0], m[0]) + (" (rollout)" if m[1] == "rollout" else "")  # noqa: E731

    # ---------------------------------------------------- 3: oclusao
    ocl = {}
    for x in aps:
        d = M[x]
        p0, pl, pc = d["p0"], d["p_les"], d["p_ctr"]
        ok = np.isfinite(pc)
        dl, dc = p0 - pl, p0 - pc
        ocl[x] = dict(p0=float(np.mean(p0)), dles=float(np.mean(dl)), dctr=float(np.nanmean(dc)),
                      maior=float(np.mean(dl[ok] > dc[ok])),
                      vira=float(np.mean((p0 >= .5) & (pl < .5)) / max(1e-9, np.mean(p0 >= .5))),
                      n=int(len(p0)), sens=float(np.mean(d["p"] >= .5)))

    # ---------------------------------------------------- 4: base x otimizada
    sim = []
    for b, o in PARES:
        if b in M and o in M:
            rs, ious = [], []
            for gb, go in zip(grades[(b, "gradcam")], grades[(o, "gradcam")]):
                rs.append(np.corrcoef(_rank(gb.ravel()), _rank(go.ravel()))[0, 1])
                tb, to = gb >= np.quantile(gb, .8), go >= np.quantile(go, .8)
                ious.append((tb & to).sum() / max(1, (tb | to).sum()))
            sim.append(dict(a=b, b=o, spearman=float(np.nanmedian(rs)), iou20=float(np.median(ious))))

    # ---------------------------------------------------- figuras
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for m in metodos:
        ax.plot(C.ORCAMENTOS, [rec(cob[m][p]) for p in C.ORCAMENTOS], "-o", ms=3, label=nome(m))
    ax.plot(C.ORCAMENTOS, C.ORCAMENTOS, "k--", lw=1, label="acaso")
    ax.set_xlabel("fração da retina destacada pelo mapa")
    ax.set_ylabel("fração das lesões com ≥1 célula destacada")
    ax.set_title(f"Lesões encontradas pelo mapa ({len(stems)} olhos, {n_les} lesões)", fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(sai / "figura_cobertura.png", dpi=140)
    plt.close(fig)

    # exemplos: olhos com mais tipos de lesao e area intermediaria (deterministico)
    pont = []
    for s in stems:
        u, por = C.mascaras(s, C.EVAL)
        pont.append((sum(por[t].any() for t in C.TIPOS), -abs(u.mean() - 0.02), s))
    exemplos = [s for _, _, s in sorted(pont, reverse=True)[:4]]
    cols = 2 + len(metodos)
    fig, axs = plt.subplots(len(exemplos), cols, figsize=(2.1 * cols, 2.2 * len(exemplos)))
    axs = np.atleast_2d(axs)
    for r, s in enumerate(exemplos):
        i = stems.index(s)
        raw = C.imagem(s, C.EVAL)
        _, por = C.mascaras(s, C.EVAL)
        anot = raw.astype(np.float32) / 255
        for t in C.TIPOS:
            anot[binary_dilation(por[t], iterations=2)] = np.array(CORES[t])   # so para enxergar
        axs[r, 0].imshow(raw)
        axs[r, 1].imshow(anot)
        for c, m in enumerate(metodos):
            axs[r, 2 + c].imshow(raw)
            axs[r, 2 + c].imshow(C.amplia(M[m[0]]["_metodos"][m[1]][i]), cmap="jet", alpha=.45)
            if r == 0:
                axs[r, 2 + c].set_title(nome(m), fontsize=7)
            axs[r, 2 + c].text(4, 30, f"p={M[m[0]]['p'][i]:.2f}", color="w", fontsize=7)
        if r == 0:
            axs[r, 0].set_title("imagem", fontsize=7)
            axs[r, 1].set_title("especialista (EX amarelo, HE vermelho,\nMA verde, SE azul)", fontsize=6)
        axs[r, 0].set_ylabel(s, fontsize=6)
    for a_ in axs.ravel():
        a_.set_xticks([])
        a_.set_yticks([])
    fig.tight_layout()
    fig.savefig(sai / "figura_mapas.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------- relatorio
    L = [f"# Explicabilidade das versões v2 — DDR, {len(stems)} olhos positivos, {n_les} lesões\n",
         "Atribuição: Grad-CAM no ponto mais próximo da decisão (CNN: Mixed_7c/mixed10 8×8; CvT-13: "
         "tokens que entram no último bloco 19×19; RETFound: tokens do último bloco 28×28) e, no RETFound, também a "
         "atenção recebida propagada. Lesões = componentes conexas das máscaras dos especialistas. "
         "Grade comum 16×16 em 512 px. Pesos: " + ", ".join(
             f"{x} ({str(M[x]['pesos']).split('/')[-1]}, época {int(M[x]['epoca'])})" for x in aps) + ".\n",
         "## 1. Lesões encontradas pelo mapa (fração com ≥1 célula destacada)\n",
         "| versão | 10% | 20% | 30% | 50% | EX @20% | HE @20% | MA @20% | SE @20% | massa na lesão | pico na lesão |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in metodos:
        L.append(f"| {nome(m)} | " + " | ".join(f"{rec(cob[m][p]):.3f}" for p in (0.10, 0.20, 0.30, 0.50))
                 + " | " + " | ".join(f"{rec(cob_t[m][t]):.3f}" for t in C.TIPOS)
                 + f" | {np.mean(massa[m]):.3f} | {np.mean(ponto[m]):.2f} |")
    L.append("| acaso | 0.100 | 0.200 | 0.300 | 0.500 | 0.200 | 0.200 | 0.200 | 0.200 | — | — |\n")
    L += ["## 2. Oclusão: apagar as lesões muda a decisão?\n",
          "| versão | sens. (p≥0,5) | p médio | Δ apagar lesões | Δ apagar controle | Δles > Δctr | vira para negativo |",
          "|---|---|---|---|---|---|---|"]
    for x in aps:
        o = ocl[x]
        L.append(f"| {ROTULO.get(x, x)} | {o['sens']:.2f} | {o['p0']:.3f} | {o['dles']:.3f} | {o['dctr']:.3f} | "
                 f"{o['maior']:.0%} | {o['vira']:.0%} |")
    if sim:
        L += ["\n## 3. A mesma rede olha para o mesmo lugar?\n",
              "| par | Spearman mediano (células 16×16) | sobreposição mediana das 20% mais salientes |", "|---|---|---|"]
        for d in sim:
            L.append(f"| {ROTULO[d['a']]} × {ROTULO[d['b']]} | {d['spearman']:.2f} | {d['iou20']:.2f} |")
    L.append("\nFiguras: `figura_cobertura.png`, `figura_mapas.png`.")
    (sai / "RELATORIO_XAI.md").write_text("\n".join(L) + "\n")
    json.dump(dict(cobertura={nome(m): {str(p): rec(cob[m][p]) for p in C.ORCAMENTOS} for m in metodos},
                   oclusao=ocl, similaridade=sim, n_olhos=len(stems), n_lesoes=n_les),
              open(sai / "xai_stats.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
