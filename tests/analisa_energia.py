"""Resumo do experimento do clock da Grace (gh200_energia.srm): para cada rodada e condicao, o clock real da sonda
antes, durante e depois da carga, junto com a potencia do modulo, da Grace e da GPU, o clock da GPU, os motivos de
limitacao da GPU e a temperatura.
    python3 v2/tests/analisa_energia.py v2/results/gh200_host/energia_<...>
Grava resumo.json na pasta.
"""
import json
import os
import statistics as st
import sys

D = sys.argv[1]
BITS = {"cap_sw": 0x4, "hw_lento": 0x8, "term_sw": 0x20, "term_hw": 0x40, "freio": 0x80}


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


def sonda(rot, nome):
    p = os.path.join(D, f"{rot}_{nome}.json")
    if not os.path.exists(p):
        return []
    r = json.load(open(p))
    return [(r["t0_epoch"] + t / 1000, g) for t, g, _ in r["serie"]]


def est(v):
    if not v:
        return {}
    s = sorted(v)
    return dict(media=round(st.mean(v), 3), p05=round(s[len(s) // 20], 3), min=round(s[0], 3),
                abaixo_2_6=round(sum(x < 2.6 for x in v) / len(v), 3))


def latencias(s, ini, fim):
    """ms ate a primeira janela < 3,0 GHz depois do inicio da carga; ms ate o clock ficar >= 3,1 por 0,5 s apos o fim."""
    queda = next((round((t - ini) * 1000) for t, g in s if ini <= t <= fim and g < 3.0), None)
    volta = None
    dep = [(t, g) for t, g in s if t >= fim]
    for i, (t, g) in enumerate(dep):
        if all(gg >= 3.1 for tt, gg in dep[i:] if tt <= t + 0.5) and dep[-1][0] >= t + 0.5:
            volta = round((t - fim) * 1000)
            break
    return queda, volta


saida = {}
for rot in ("padrao", "alto"):
    amos = jl(os.path.join(D, f"{rot}_amostras.jsonl"))
    temps = jl(os.path.join(D, f"{rot}_temps.jsonl"))
    for c in jl(os.path.join(D, f"{rot}_condicoes.jsonl")):
        ini, fim = c["inicio"], c["inicio"] + c["seg"]
        s = sonda(rot, c["nome"])
        if not s:
            continue
        a = [r for r in amos if ini + 0.5 <= r["t"] < fim]
        a0 = [r for r in amos if ini - 3.5 <= r["t"] < ini]

        def m(k, rr=a, f=st.mean):
            v = [r[k] for r in rr if r.get(k) is not None]
            return round(f(v), 1) if v else None
        tz = [r for r in temps if ini - 1 <= r["t"] <= fim + 0.5]
        tmax = [max(x for x in r["z"] if x is not None) for r in tz]
        q, v = latencias(s, ini, fim)
        saida[f"{rot}/{c['nome']}"] = dict(
            antes=est([g for t, g in s if ini - 3.8 <= t < ini]),
            carga=est([g for t, g in s if ini + 0.5 <= t < fim]),
            depois=est([g for t, g in s if fim + 0.5 <= t]),
            queda_ms=q, volta_ms=v,
            pot=dict(mod=m("mod"), mod_max=m("mod", f=max), mod_nvml=m("mod_nvml"), mod_nvml_max=m("mod_nvml", f=max),
                     grace=m("grace"), cpu=m("cpu"), sysio=m("sysio"), gpu=m("gpu"), gpu_max=m("gpu", f=max),
                     mod_out=m("mod_out"), mod_antes=m("mod", a0), grace_antes=m("grace", a0)),
            gpu_sm=m("sm"), gpu_temp_max=m("tgpu", f=max),
            motivos={k: round(sum(bool(r["mot"] & b) for r in a) / len(a), 3) if a else None for k, b in BITS.items()},
            temp_zona_max=dict(inicio=tmax[0] if tmax else None, fim=max(tmax) if tmax else None))

json.dump(saida, open(os.path.join(D, "resumo.json"), "w"), indent=1)
cab = f"{'condicao':26s} {'antes':>6s} {'carga':>6s} {'p05':>5s} {'<2,6':>5s} {'depois':>6s} {'queda':>6s} {'volta':>6s} " \
      f"{'mod W':>6s} {'max':>5s} {'grace':>6s} {'cpu':>5s} {'gpu W':>6s} {'SM':>5s} {'cap':>5s} {'term':>5s} {'T zona':>11s}"
print(cab)
for k, r in saida.items():
    p = r["pot"]
    print(f"{k:26s} {r['antes'].get('media', 0):6.2f} {r['carga'].get('media', 0):6.2f} {r['carga'].get('p05', 0):5.2f} "
          f"{r['carga'].get('abaixo_2_6', 0):5.2f} {r['depois'].get('media', 0):6.2f} {str(r['queda_ms']):>6s} {str(r['volta_ms']):>6s} "
          f"{str(p['mod']):>6s} {str(p['mod_max']):>5s} {str(p['grace']):>6s} {str(p['cpu']):>5s} {str(p['gpu']):>6s} "
          f"{str(r['gpu_sm']):>5s} {str(r['motivos']['cap_sw']):>5s} {str(r['motivos']['term_sw']):>5s} "
          f"{str(r['temp_zona_max']['inicio']):>5s}->{str(r['temp_zona_max']['fim']):>5s}")
