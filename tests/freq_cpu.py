"""Amostra a frequencia (scaling_cur_freq) dos nucleos HCPA_ALVO a cada HCPA_MS ms por HCPA_SEG s, preso ao nucleo
HCPA_PRESO (fora dos medidos). Grava a serie em HCPA_SAIDA/HCPA_NOME.json e imprime o resumo."""
import json
import os
import statistics as st
import time
alvo = [int(x) for x in os.environ["HCPA_ALVO"].split(",")]
os.sched_setaffinity(0, {int(os.environ["HCPA_PRESO"])})
ms = float(os.environ.get("HCPA_MS", "10"))
seg = float(os.environ.get("HCPA_SEG", "15"))
arq = [open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq") for c in alvo]
serie, t0 = [], time.perf_counter()
while time.perf_counter() - t0 < seg:
    v = []
    for f in arq:
        f.seek(0)
        v.append(int(f.read()) / 1e3)
    serie.append((round((time.perf_counter() - t0) * 1e3, 1), v))
    time.sleep(ms / 1e3)
tudo = [x for _, v in serie for x in v]
r = dict(nome=os.environ.get("HCPA_NOME", "freq"), nucleos=alvo, amostras=len(serie),
         mhz_mediana=round(st.median(tudo), 0), mhz_min=round(min(tudo), 0), mhz_p05=round(sorted(tudo)[len(tudo) // 20], 0),
         mhz_max=round(max(tudo), 0))
print("[freq]", json.dumps(r), flush=True)
json.dump(dict(r, serie=serie), open(f"{os.environ.get('HCPA_SAIDA', '/tmp')}/{r['nome']}.json", "w"))
