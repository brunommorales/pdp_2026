"""Amostrador do lado do sistema operacional e do firmware para o achado do clock da Grace (gh200_causa.srm).
A cada HCPA_MS ms (padrao 20) le, para cada nucleo de HCPA_NUCLEOS (ex.: "71,143"):
  mx, mn   teto e piso que o kernel impoe ao cpufreq (scaling_max_freq/min, kHz): mudam se o kernel limitar a CPU
           (resfriamento termico, QoS, notificacao do firmware)
  hp, np   highest_perf e nominal_perf do CPPC (lidos dos registros que o firmware publica)
  ref,dl   feedback_ctrs do CPPC: contadores de referencia e de desempenho entregue (o clock entregue sai da razao)
A cada 100 ms, os dispositivos de resfriamento do kernel com estado diferente de zero (cooling_device cur_state).
Saida: HCPA_SAIDA/<HCPA_NOME>_os.jsonl. Termina quando o arquivo HCPA_PARE passa a existir.
"""
import glob
import json
import os
import time

ms = float(os.environ.get("HCPA_MS", "20")) / 1000
nuc = [int(x) for x in os.environ["HCPA_NUCLEOS"].split(",")]
saida, nome, parar = os.environ["HCPA_SAIDA"], os.environ["HCPA_NOME"], os.environ["HCPA_PARE"]
c = "/sys/devices/system/cpu"


def abre(p):
    try:
        return os.open(p, os.O_RDONLY)
    except OSError:
        return None


fds = {n: {k: abre(f"{c}/cpu{n}/{p}") for k, p in (("mx", "cpufreq/scaling_max_freq"), ("mn", "cpufreq/scaling_min_freq"),
                                                     ("hp", "acpi_cppc/highest_perf"), ("np", "acpi_cppc/nominal_perf"),
                                                     ("fb", "acpi_cppc/feedback_ctrs"))} for n in nuc}
resf = []
for d in sorted(glob.glob("/sys/class/thermal/cooling_device*"), key=lambda p: int(p.split("device")[1])):
    try:
        if int(open(f"{d}/max_state").read()) > 0:
            resf.append((int(d.split("device")[1]), os.open(f"{d}/cur_state", os.O_RDONLY)))
    except OSError:
        pass


def le(fd):
    return os.pread(fd, 128, 0).decode().strip() if fd is not None else None


with open(os.path.join(saida, f"{nome}_os.jsonl"), "w", buffering=1) as f:
    f.write(json.dumps(dict(resfriamento_monitorados=[i for i, _ in resf])) + "\n")
    prox, i = time.time(), 0
    while True:
        i += 1
        if i % 25 == 0 and os.path.exists(parar):
            break
        r = {"t": round(time.time(), 4)}
        for n, d in fds.items():
            v = {}
            for k in ("mx", "mn", "hp", "np"):
                x = le(d[k])
                v[k] = int(x) if x and x.lstrip("-").isdigit() else x
            fb = le(d["fb"])
            if fb:
                p = dict(kv.split(":") for kv in fb.split())
                v["ref"], v["dl"] = int(p["ref"]), int(p["del"])
            r[str(n)] = v
        if i % 5 == 0:
            r["resf"] = {str(k): int(le(fd)) for k, fd in resf if le(fd) not in ("0", None)}
        f.write(json.dumps(r) + "\n")
        prox += ms
        time.sleep(max(0.0, prox - time.time()))
