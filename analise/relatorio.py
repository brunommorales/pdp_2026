#!/usr/bin/env python3
"""Gera o relatorio 'energia ate a qualidade clinica' (Markdown + CSVs).

    v2/tools/incontainer.sh pt python3 /v2/analise/relatorio.py                 # bateria
    v2/tools/incontainer.sh pt python3 /v2/analise/relatorio.py --testes        # testes de 10/11
Saida: v2/analise/saida[_testes]/relatorio.md e *.csv
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analises as A  # noqa: E402
import dados as D  # noqa: E402


def grava_csv(path, linhas):
    if not linhas:
        return
    campos = []
    for l in linhas:
        for k in l:
            if k not in campos:
                campos.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        for l in linhas:
            w.writerow({k: (str(v) if isinstance(v, tuple) else v) for k, v in l.items()})


def fmt(v, p=3):
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    if isinstance(v, float):
        return f"{v:.{p}f}"
    return str(v)


def tabela(linhas, colunas, precisao=None):
    precisao = precisao or {}
    if not linhas:
        return "_sem dados suficientes ainda_\n"
    s = "| " + " | ".join(c[1] for c in colunas) + " |\n|" + "---|" * len(colunas) + "\n"
    for l in linhas:
        s += "| " + " | ".join(fmt(l.get(c[0]), precisao.get(c[0], 3)) for c in colunas) + " |\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testes", action="store_true", help="usa os testes de 10/11 (v2/results) em vez da bateria")
    a = ap.parse_args()
    raiz = os.path.join(D.V2, "results" if a.testes else "bateria")
    saida = os.path.join(D.V2, "analise", "saida_testes" if a.testes else "saida")
    os.makedirs(saida, exist_ok=True)
    t0 = time.time()
    runs = D.carregar_tudo(raiz)
    if not runs:
        print("nenhuma execucao completa em", raiz); return
    etc = A.etc_por_execucao(runs)
    cel = A.resumo_celulas(etc)
    efe = A.efeitos_decisoes(etc)
    dec = A.decomposicao(etc)
    sel = A.seletor(runs, etc)
    sel_r = A.resumo_seletor(sel)
    par = A.politicas_parada(runs)
    par_r = A.resumo_parada(par, ("dataset", "abordagem"))
    pv = A.preco_velocidade(etc)
    for nome, l in (("etc_por_execucao", etc), ("celulas", cel), ("efeitos_decisoes", efe), ("decomposicao", dec),
                    ("seletor", sel_r), ("parada_por_abordagem", par_r), ("preco_velocidade", pv)):
        grava_csv(os.path.join(saida, nome + ".csv"), l)

    n_cel = len({tuple(r[k] for k in A.CHAVE_CEL) for r in runs})
    md = [f"# Energia até a qualidade clínica — {'testes de 10/11' if a.testes else 'bateria v2'}\n",
          f"Gerado em {time.strftime('%F %T')} a partir de **{len(runs)} execuções completas** em {n_cel} células.\n",
          "Energia = contador de hardware das GPUs, janelas de treino + validação somadas até a 1ª época em que o "
          "alvo foi atingido na metade **A** da validação (decisão); qualidade medida na metade **B** (avaliação), "
          f"com o limiar fixado em A; mediana de {D.K_DIVISOES} divisões A/B estratificadas. "
          "**Alvo principal:** especificidade ≥ 85% com sensibilidade ≥ 95% (ponto de rastreio), pré-especificado "
          "em 10/11/2026 antes dos resultados da bateria e reportado nos dois datasets (coluna `atinge principal`). "
          "**Alvo das análises de energia (seções 1–6):** HCPA = alvo principal; DDR = `rast95rel_0.97`, porque no DDR "
          "nenhuma abordagem atinge o alvo principal em 200 épocas (decisão de 11/11/2026, sem alterar o alvo "
          "pré-registrado). Referências: `idx` = sens ≥ 85% e espec ≥ 82,5% (desfechos do "
          "ensaio pivotal do IDx-DR, Abràmoff et al., npj Digit Med 2018); `rast95_0.90`; `auc0.97`; "
          "`rast95rel_0.97` = 97% da melhor espec@95 típica do dataset "
          f"(referências: {', '.join(f'{k} {v:.3f} com {D.REF_N[k]} execuções de 1 GPU' for k, v in D.REF_SPEC95.items())}; "
          + ("definitivas: B1 completa). " if D.REF_N and all(n >= 140 for n in D.REF_N.values())
             else "provisórias até a B1 completa, 140 execuções por dataset). ") +
          "`ETC total` soma o custo fixo da execução (decodificação, compilação/aquecimento, ociosidade).\n"]
    md.append("\n## 1. Energia até o alvo clínico, por célula\n")
    md.append("`alvo` = alvo das análises de energia no dataset; `atinge` = fração (execuções × divisões A/B) que o "
              "atinge; `atinge principal` = idem para o alvo principal pré-registrado.\n\n")
    md.append(tabela(cel, [("bateria", "bateria"), ("ngpus", "GPUs"), ("arch", "arq."), ("dataset", "dataset"),
                           ("abordagem", "abordagem"), ("n", "n"), ("alvo_usado", "alvo"),
                           ("atinge_principal", "atinge principal"), ("atinge", "atinge"), ("etc_kwh", "ETC kWh"),
                           ("etc_total_kwh", "ETC total kWh"), ("epoca_alvo", "época alvo"),
                           ("tempo_alvo_min", "min até alvo"), ("E_200_kwh", "kWh 200 ép."),
                           ("frac_energia_apos", "frac. após alvo"), ("aucB", "AUC B"), ("spec85B", "espec. B"),
                           ("test_auc", "AUC teste")],
                    {"atinge": 2, "atinge_principal": 2, "epoca_alvo": 0, "tempo_alvo_min": 1, "frac_energia_apos": 2, "aucB": 4,
                     "spec85B": 3, "test_auc": 4}))
    md.append("\n### 1b. Todos os alvos: fração que atinge e época mediana (por dataset, abordagem e escala)\n")
    resumo_alvos = []
    for (ds, n, ap), ls in sorted(A._agrupa(etc, ("dataset", "ngpus", "abordagem")).items()):
        d = {"dataset": D.DS.get(ds, ds), "ngpus": n, "abordagem": ap}
        for alvo in D.ALVOS:
            la = [l for l in ls if l["alvo"] == alvo]
            ep = [l["epoca_alvo"] for l in la if "epoca_alvo" in l]
            d[alvo] = f"{np.mean([l['frac_atinge'] for l in la]):.2f} / ép. {np.median(ep):.0f}" if ep else "0.00 / —"
        resumo_alvos.append(d)
    md.append(tabela(resumo_alvos, [("dataset", "dataset"), ("ngpus", "GPUs"), ("abordagem", "abordagem")]
                     + [(a, a) for a in D.ALVOS]))
    md.append("\n## 2. Efeito de cada decisão na energia até o alvo (razão geométrica pareada, IC 95% bootstrap)\n")
    md.append("Razão < 1 = a decisão REDUZ a energia até o alvo. Pares: mesma semente, célula e escala. "
              "`*` RETFound roda em BF16 eager: o contraste mistura modelo e precisão.\n\n")
    md.append(tabela(efe, [("efeito", "efeito"), ("decisao", "comparação"), ("pares", "pares"), ("razao", "razão"),
                           ("ic95_inf", "IC inf"), ("ic95_sup", "IC sup"), ("so_um_atinge", "só um atinge")]))
    md.append("\n## 3. Quanto da variação de log(ETC) cada fator explica\n")
    md.append(tabela(dec, [("termo", "termo"), ("r2", "R² do modelo"), ("queda_r2", "queda de R² sem o termo"),
                           ("r2_parcial", "R² parcial")]))
    md.append("\n## 4. Escolher cedo a configuração mais barata (1 GPU)\n")
    md.append("Arrependimento = (energia até o alvo da escolha + energia de perfilar as demais por k épocas) / "
              "(energia até o alvo da melhor escolha possível) − 1. `falha` = a escolha nunca atinge o alvo.\n\n")
    md.append(tabela(sel_r, [("metodo", "método"), ("k", "k épocas"), ("instancias", "instâncias"),
                             ("arrep_mediana", "arrep. mediano"), ("arrep_p90", "arrep. p90"), ("falha", "falha")]))
    md.append("\n## 5. Políticas de parada: energia economizada × qualidade clínica (em B)\n")
    md.append("Referência = 200 épocas com checkpoint pela melhor AUC em A. `alvo em B` = fração das divisões em "
              "que o checkpoint escolhido cumpre o alvo de análise do dataset na metade B.\n\n")
    md.append(tabela(par_r, [("dataset", "dataset"), ("abordagem", "abordagem"), ("politica", "política"), ("economia_energia", "energia economizada"),
                             ("delta_aucB", "Δ AUC B"), ("delta_spec95B", "Δ espec@95 B"), ("alvo_em_B", "alvo em B"),
                             ("epoca_parada", "época de parada")],
                     {"economia_energia": 2, "delta_aucB": 4, "delta_spec95B": 3, "alvo_em_B": 2, "epoca_parada": 0}))
    md.append("\n## 6. Preço da velocidade ao escalar\n")
    md.append(tabela(pv, [("arch", "arq."), ("dataset", "dataset"), ("abordagem", "abordagem"), ("ngpus", "GPUs"),
                          ("energia_extra_pct", "% energia a mais"), ("tempo_economizado_pct", "% tempo economizado"),
                          ("wh_por_min_economizado", "Wh por min economizado")],
                  {"energia_extra_pct": 1, "tempo_economizado_pct": 1, "wh_por_min_economizado": 1}))
    open(os.path.join(saida, "relatorio.md"), "w").write("".join(md))
    print(f"[ok] {len(runs)} execucoes, relatorio em {saida}/relatorio.md ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
