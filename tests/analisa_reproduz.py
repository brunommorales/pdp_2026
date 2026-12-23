"""Analise de v2/tests/gh200_reproduz.srm.
  python3 v2/tests/analisa_reproduz.py <pasta_do_no>      -> <pasta>/resumo.json e uma linha de resumo
  python3 v2/tests/analisa_reproduz.py                    -> consolida v2/results/gh200_host/reproduz/*/ em
                                                             consolidado.json e consolidado.md (na mesma pasta)
Criterio de reproducao (nucleo = ultimo do modulo 0; outro = ultimo do modulo 1): com a GPU 0 ocupada (kernel de espera),
o teto do cpufreq do nucleo cai para <= 2,0 GHz e o clock real fica < 2,6 GHz em >= 50% do tempo depois do primeiro corte;
parado, com a GPU 1 ocupada e no outro modulo o clock fica < 2,6 GHz em <= 2% do tempo.
"""
import glob
import json
import os
import statistics as st
import sys

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "gh200_host", "reproduz")


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


def no_unico(d):
    pl = json.load(open(f"{d}/plataforma.json"))
    m0, m1 = pl["ultimo_nucleo_modulo"][:2]
    ctl = pl.get("powerd_controle") or ""
    ev = [l.split() for l in open(f"{d}/eventos.txt") if len(l.split()) >= 3]
    ctrl = [(float(e[0]), int(e[3])) for e in ev if e[1] == "powerd" and e[2] == ctl]
    teto = {}
    for e in ev:
        if e[1].startswith("teto"):
            teto.setdefault(e[1][4:], []).append((float(e[0]), int(e[2])))
    son = {}
    for n in (m0, m1):
        try:
            r = json.load(open(f"{d}/sonda_n{n}.json"))
            son[n] = [(r["t0_epoch"] + t / 1000, g) for t, g, _ in r["serie"]]
        except (OSError, KeyError):
            son[n] = []
    seg = {}
    for c in jl(f"{d}/cargas.jsonl"):
        a, b = seg.get(c["nome"], (9e18, 0))[:2]
        seg[c["nome"]] = (min(a, c["inicio"]), max(b, c["fim"]), c.get("n", 0))
    res = dict(no=pl["no"], fabricante=pl["dmi"]["sys_vendor"], produto=pl["dmi"]["product_name"],
               bios=f"{pl['dmi']['bios_vendor']} {pl['dmi']['bios_version']} ({pl['dmi']['bios_date']})",
               driver=pl["driver"], pacote=pl["pacote_powerd"], servico=pl["servico"], powerd=bool(pl["powerd_pid"]),
               nucleos=[m0, m1], condicoes={})
    for nome, (a, b, npul) in seg.items():
        lin = dict(seg_s=round(b - a, 1))
        r = [ns for t, ns in ctrl if a <= t < b]
        lin["controle_execucoes"], lin["controle_cpu_ms"] = len(r), round(sum(r) / 1e6, 2)
        corte = [t for t, v in teto.get(m0, []) if a <= t < b + 0.3 and v <= 3_000_000][:1]
        tick = [(t, ns) for t, ns in ctrl if t >= a][:1]
        lin["primeiro_corte_s"] = round(corte[0] - a, 3) if corte else None
        lin["primeira_checagem_s"] = round(tick[0][0] - a, 3) if tick else None
        # CPU da checagem: o amostrador as vezes ve a mesma execucao em duas leituras (0 ns e depois o resto)
        lin["primeira_checagem_ns"] = sum(ns for t, ns in ctrl if tick and tick[0][0] <= t <= tick[0][0] + 0.01) if tick else None
        a2 = corte[0] if corte else a + 0.5
        for n in (m0, m1):
            ch = [v for t, v in teto.get(n, []) if a <= t < b]
            vig = [v for t, v in teto.get(n, []) if t < a][-1:]
            g = [x for t, x in son[n] if a + 0.5 <= t < b]
            g2 = [x for t, x in son[n] if a2 <= t < b]
            lin[f"n{n}"] = dict(teto_min=min(ch + vig) if ch + vig else None,
                                clock_medio=round(st.mean(g), 2) if g else None,
                                abaixo_2_6=round(sum(x < 2.6 for x in g) / len(g), 3) if g else None,
                                abaixo_2_6_pos_corte=round(sum(x < 2.6 for x in g2) / len(g2), 3) if g2 else None,
                                clock_medio_pos_corte=round(st.mean(g2), 2) if g2 else None)
        if "pulsos" in nome and npul:
            per = (b - a) / npul
            fases = [round(((t - a) % per), 3) for t, ns in ctrl if a <= t < b and ns < 100_000]
            lin["fase_checagens_s"] = fases[:8]
            lin["engatou"] = bool(corte)
        res["condicoes"][nome] = lin
    fs = jl(f"{d}/fase.jsonl")
    tab = {}
    for x in fs:
        tab.setdefault(x["offset"], []).append(x)
    res["fase"] = {str(o): dict(engatou=sum(x["engatou"] for x in v), tentativas=len(v),
                               util_em_T=[x["util_em_T"] for x in v], pulso_ms=[x["pulso_ms"] for x in v])
                   for o, v in sorted(tab.items())}
    c = res["condicoes"]
    g0 = next((v for k, v in c.items() if k.endswith("_espera") and k.startswith("gpu" + "0")), None)
    g1 = next((v for k, v in c.items() if k.endswith("_espera") and not k.startswith("gpu0")), None)
    pa = c.get("parado")
    ok = lambda v, n, lim: v is not None and v[f"n{n}"]["abaixo_2_6"] is not None and v[f"n{n}"]["abaixo_2_6"] <= lim
    res["reproduz"] = bool(g0 and g0[f"n{m0}"]["teto_min"] and g0[f"n{m0}"]["teto_min"] <= 2_000_000
                           and (g0[f"n{m0}"]["abaixo_2_6_pos_corte"] or 0) >= 0.5 and ok(g0, m1, 0.02)
                           and ok(g1, m0, 0.02) and ok(pa, m0, 0.02))
    # o controle e ativado na 1a checagem depois do inicio (execucao longa) e o teto cai nela ou na seguinte (50 ms)
    corte_na_checagem = [0 <= v["primeiro_corte_s"] - v["primeira_checagem_s"] <= 0.06 and v["primeira_checagem_ns"] > 100_000
                         for k, v in c.items()
                         if k.startswith("gpu0") and v["primeiro_corte_s"] is not None and v["primeira_checagem_s"] is not None]
    res["corte_na_primeira_checagem"] = f"{sum(corte_na_checagem)}/{len(corte_na_checagem)}"
    json.dump(res, open(f"{d}/resumo.json", "w"), indent=1)
    return res


def linha(r):
    c = r["condicoes"]
    m0, m1 = r["nucleos"]
    f = lambda k, n=None: (c[k][f"n{n or m0}"]["clock_medio"], c[k][f"n{n or m0}"]["abaixo_2_6"]) if k in c else (None, None)
    pul = next((v for k, v in c.items() if "pulsos" in k), {})
    return (f"{r['no']}: {r['fabricante']} / {r['produto']}, BIOS {r['bios']}; driver {r['driver']} | "
            f"parado {f('parado')} | gpu1 {f(next((k for k in c if k.endswith('_espera') and not k.startswith('gpu0')), 'x'))} | "
            f"gpu0 espera {f('gpu0_espera')} (outro modulo {f('gpu0_espera', m1)}) | gpu0 matmul {f('gpu0_matmul')} | "
            f"pulsos engatou={pul.get('engatou')} fases {pul.get('fase_checagens_s', [])[:4]} | corte na checagem "
            f"{r['corte_na_primeira_checagem']} | REPRODUZ={r['reproduz']}")


def consolida():
    rs = []
    for d in sorted(glob.glob(os.path.join(RAIZ, "*_*"))):
        log = os.path.join(RAIZ, "..", "..", "..", "..", "logs", f"gh200_repro_{d.rsplit('_', 1)[-1]}.out")
        if os.path.exists(f"{d}/plataforma.json") and os.path.exists(log) and "== fim" in open(log).read():
            try:
                rs.append(no_unico(d))
            except Exception as e:  # noqa: BLE001
                print(f"{d}: erro {e!r}")
    md = ["| nó | fabricante / produto | BIOS | parado | GPU 1 | GPU 0 espera | GPU 0 matmul | outro módulo (GPU 0) | pulsos 100 ms/1 s | reproduz |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    fase = {}
    for r in rs:
        c, (m0, m1) = r["condicoes"], r["nucleos"]
        cel = lambda k, n=None: (f"{c[k][f'n{n or m0}']['clock_medio']} GHz, {round(100 * c[k][f'n{n or m0}']['abaixo_2_6'])}%"
                                 if k in c and c[k][f"n{n or m0}"]["abaixo_2_6"] is not None else "-")
        k1 = next((k for k in c if k.endswith("_espera") and not k.startswith("gpu0")), "x")
        pul = next((v for k, v in c.items() if "pulsos" in k), {})
        md.append(f"| {r['no']} | {r['fabricante']} / {r['produto']} | {r['bios']} | {cel('parado')} | {cel(k1)} | "
                  f"{cel('gpu0_espera')} | {cel('gpu0_matmul')} | {cel('gpu0_espera', m1)} | "
                  f"{'cortou' if pul.get('engatou') else 'não cortou'} (fase {pul.get('fase_checagens_s', ['-'])[0]} s) | "
                  f"{'sim' if r['reproduz'] else 'NÃO'} |")
        for o, v in r["fase"].items():
            a = fase.setdefault(o, [0, 0, [], []])
            a[0] += v["engatou"]; a[1] += v["tentativas"]
            a[2 if v["engatou"] else 3].extend(v["util_em_T"])
    tent = [x for r in rs for x in jl(os.path.join(glob.glob(os.path.join(RAIZ, f"{r['no']}_*"))[-1], "fase.jsonl"))]
    bate = sum(x["engatou"] == ((x["util_em_T"] or 0) > 2) for x in tent)
    ocup = [x for x in tent if x["offset"] >= 0 and x["offset"] * 1000 < x["pulso_ms"] - 5]
    md += ["", f"Reproduz em {sum(r['reproduz'] for r in rs)} de {len(rs)} nós.", "",
           f"Prova da fase: {len(tent)} tentativas em {sum(bool(r['fase']) for r in rs)} nós; o daemon ativou o controle em "
           f"{sum(x['engatou'] for x in tent)}; 'ativou' coincide com 'utilização NVML > 2% na checagem' em {bate} de {len(tent)}. "
           f"Checagens com a GPU fisicamente ocupada (durante o pulso): {len(ocup)}, ativou em {sum(x['engatou'] for x in ocup)}.", "",
           "Prova da fase (pulsos isolados de 100 ms; offset = checagem da thread de controle menos o início do pulso):", "",
           "| offset (s) | engatou / tentativas | utilização NVML na checagem |", "|---|---|---|"]
    for o in sorted(fase, key=float):
        e, t, _, _ = fase[o]
        md.append(f"| {float(o):+.2f} | {e} / {t} | {sorted(set(fase[o][2] + fase[o][3]), key=lambda u: (u is None, u))} |")
    json.dump(rs, open(os.path.join(RAIZ, "consolidado.json"), "w"), indent=1)
    open(os.path.join(RAIZ, "consolidado.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(linha(no_unico(sys.argv[1])))
    else:
        consolida()
