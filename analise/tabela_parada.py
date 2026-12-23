"""Tabela de quatro colunas: energia de 200 epocas x ate o alvo x regra realizavel x qualidade em B.

    v2/tools/incontainer.sh pt python3 /v2/analise/tabela_parada.py      # -> saida/tabela_parada.{md,csv}

Por dataset e numero de GPUs (GH200 e H100 juntas; mediana sobre execucoes x divisoes A/B):
  200 ep.   energia das 200 epocas (treino + validacao + custo fixo da execucao)
  ate alvo  energia ate a 1a epoca em que o alvo e cumprido na metade A (limite inferior; mesma
            fronteira: treino + validacao ate ali + custo fixo); so execucoes/divisoes que atingem
  regra     "alvo + paciencia 10": depois de cumprir o alvo em A, segue ate a AUC em A passar 10
            epocas sem melhorar e entrega o melhor checkpoint (politica alvo+pac10 de analises.py)
  B         fracao das divisoes em que o checkpoint entregue cumpre o alvo na metade B (limiar
            fixado em A): 200 epocas (melhor AUC em A) / 1o cruzamento / regra
Posicao = ordem crescente de energia dentro do dataset e da escala (1 = mais barata).
"""
import collections
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analises as A  # noqa: E402
import dados as D  # noqa: E402

NOMES = {"hybrid_opt": "híbrido opt", "retfound_green": "RETFound-Green", "hybrid": "híbrido",
         "tensorflow_opt": "CNN TensorFlow opt", "pytorch_opt": "CNN PyTorch opt",
         "tensorflow_base": "CNN TensorFlow base", "pytorch_base": "CNN PyTorch base"}
ORDEM = list(NOMES)


def main():
    runs = D.carregar_tudo(os.path.join(D.V2, "bateria"))
    par = A.politicas_parada(runs)
    etc = [l for l in A.etc_por_execucao(runs, alvos=(A.ANALISE,))]
    pol = collections.defaultdict(list)
    for l in par:
        pol[(l["dataset"], l["ngpus"], l["abordagem"], l["politica"])].append(l)
    ate = collections.defaultdict(list)
    atinge = collections.defaultdict(list)
    for l in etc:
        k = (l["dataset"], l["ngpus"], l["abordagem"])
        atinge[k].append(l["frac_atinge"])
        if "etc_total_kwh" in l:
            ate[k].append(l["etc_total_kwh"])

    # 1o cruzamento, so nas divisoes que atingem o alvo em A: epoca e se o checkpoint cumpre em B
    cruz_ep, cruz_B = collections.defaultdict(list), collections.defaultdict(list)
    for r in runs:
        m = r["m"]
        mask = D.alvo_atingido(m, A.ANALISE, r["dataset"])
        for i in range(mask.shape[0]):
            if mask[i].any():
                e = int(np.argmax(mask[i]))
                k = (r["dataset"], r["ngpus"], r["abordagem"])
                cruz_ep[k].append(e + 1)
                cruz_B[k].append(bool(A._alvo_em_B(m, A.ANALISE, r["dataset"], i, e)))

    linhas = []
    for (ds, n) in sorted({(k[0], k[1]) for k in pol}, key=lambda x: (x[0] != "HCPA", x[1])):
        bloco = []
        for ap in ORDEM:
            f2 = pol.get((ds, n, ap, "fixo200"))
            if not f2:
                continue
            p10 = pol[(ds, n, ap, "alvo+pac10")]
            bloco.append(dict(
                dataset=ds, ngpus=n, abordagem=ap, versao=NOMES[ap],
                n_exec=len({(x["arch"], x["run"]) for x in f2}),
                e200=float(np.median([x["energia_kwh"] for x in f2])),
                ealvo=float(np.median(ate[(ds, n, ap)])) if ate[(ds, n, ap)] else float("nan"),
                eregra=float(np.median([x["energia_kwh"] for x in p10])),
                ep_alvo=float(np.median(cruz_ep[(ds, n, ap)])) if cruz_ep[(ds, n, ap)] else float("nan"),
                ep_regra=float(np.median([x["epoca_parada"] for x in p10])) + 1,
                atinge_A=float(np.mean(atinge[(ds, n, ap)])),
                B200=float(np.mean([x["alvo_em_B"] for x in f2])),
                Balvo=float(np.mean(cruz_B[(ds, n, ap)])) if cruz_B[(ds, n, ap)] else float("nan"),
                Bregra=float(np.mean([x["alvo_em_B"] for x in p10])),
                aucB200=float(np.mean([x["aucB"] for x in f2])),
                aucBregra=float(np.mean([x["aucB"] for x in p10]))))
        for col in ("e200", "ealvo", "eregra"):
            for i, x in enumerate(sorted(bloco, key=lambda x: x[col])):
                x[f"pos_{col}"] = i + 1
        linhas += bloco

    saida = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saida")
    with open(os.path.join(saida, "tabela_parada.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    def kwh(v):
        return f"{v:.3f}".replace(".", ",") if v == v else "—"

    def pct(v):
        return f"{100 * v:.0f}%"

    md = ["# Energia por regra de parada: 200 épocas × até o alvo × regra realizável", "",
          f"Gerado de {len(runs)} execuções (GH200 e H100 juntas; mediana sobre execuções × 5 divisões A/B).",
          "Alvo: HCPA = especificidade ≥ 85% com sensibilidade ≥ 95%; DDR = especificidade ≥ 97% da melhor",
          f"especificidade típica do dataset ({D.REF_SPEC95.get('DDR', float('nan')):.3f} × 0,97) com sensibilidade ≥ 95%.",
          "Energia em kWh por execução, sempre com a mesma fronteira: treino + validação até a parada + custo fixo",
          "da execução (leitura dos dados, compilação, aquecimento). Entre parênteses, a posição (1 = mais barata).",
          "", "- **até o alvo**: 1ª época em que o alvo é cumprido na metade A — limite inferior (só execuções que atingem);",
          "- **alvo + paciência 10**: depois de cumprir o alvo em A, segue até a AUC em A passar 10 épocas sem melhorar;",
          "  entrega o melhor checkpoint (regra realizável);",
          "- **mantém em B**: fração das divisões em que o checkpoint entregue cumpre o alvo na metade B, com o limiar",
          "  fixado em A — 200 épocas / 1º cruzamento (só divisões que atingem em A) / regra;",
          "- **atinge em A**: fração das execuções × divisões que cumprem o alvo em A em algum momento das 200 épocas;",
          "  a coluna \"até o alvo\" e a época do alvo usam só essas (nas outras, a regra treina as 200 épocas).", ""]
    for (ds, n) in sorted({(x["dataset"], x["ngpus"]) for x in linhas}, key=lambda x: (x[0] != "HCPA", x[1])):
        bl = [x for x in linhas if x["dataset"] == ds and x["ngpus"] == n]
        if len(bl) < len(ORDEM) or min(x["n_exec"] for x in bl) < 20:
            md += [f"## {ds}, {n} GPUs — em andamento ({sum(x['n_exec'] for x in bl)} execuções; só no CSV)", ""]
            continue
        md += [f"## {ds}, {n} GPU{'s' if n > 1 else ''} ({bl[0]['n_exec']} execuções por versão)", "",
               "| versão | 200 épocas | até o alvo | alvo + paciência 10 | mantém em B (200 ép. / 1º cruz. / regra) | atinge em A | época do alvo / parada da regra |",
               "|---|---|---|---|---|---|---|"]
        for x in bl:
            md.append(f"| {x['versao']} | {kwh(x['e200'])} ({x['pos_e200']}) | {kwh(x['ealvo'])} ({x['pos_ealvo']}) | "
                      f"{kwh(x['eregra'])} ({x['pos_eregra']}) | {pct(x['B200'])} / {pct(x['Balvo'])} / {pct(x['Bregra'])} | "
                      f"{pct(x['atinge_A'])} | {x['ep_alvo']:.0f} / {x['ep_regra']:.0f} |")
        md.append("")
    open(os.path.join(saida, "tabela_parada.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
