"""Amostrador de potencia, clock da GPU e temperatura do modulo GH200 da GPU 0 (v2/tests/gh200_energia.srm).
A cada HCPA_MS ms (padrao 20) grava uma linha JSON em HCPA_SAIDA/<HCPA_NOME>_amostras.jsonl:
  t        epoch (s)
  mod,grace,cpu,sysio   medidores ACPI do soquete HCPA_SOQUETE (W; media de 50 ms): modulo inteiro, Grace, nucleos, E/S
  mod_out  potencia do modulo do soquete HCPA_SOQUETE_OUTRO (W)
  gpu      potencia instantanea da GPU 0 (NVML, W); mod_nvml: potencia instantanea do modulo pelo NVML (W)
  sm       clock SM da GPU 0 (MHz); mot: motivos de limitacao do clock da GPU (mascara NVML); tgpu: temperatura (C)
  util     utilizacao da GPU 0 segundo o NVML (%)
A cada 0,5 s grava as zonas termicas ACPI (C) em <nome>_temps.jsonl. Termina com SIGTERM ou quando o arquivo HCPA_PARE
passa a existir.
"""
import glob
import json
import os
import signal
import threading
import time

import pynvml as nv

ms = float(os.environ.get("HCPA_MS", "20")) / 1000
saida, nome = os.environ["HCPA_SAIDA"], os.environ["HCPA_NOME"]
soq, soq_out = os.environ.get("HCPA_SOQUETE", "0"), os.environ.get("HCPA_SOQUETE_OUTRO", "1")
parar = os.environ.get("HCPA_PARE", "")
pare = threading.Event()
signal.signal(signal.SIGTERM, lambda *_: pare.set())

med = {}
for h in glob.glob("/sys/class/hwmon/hwmon*"):
    try:
        oem = open(f"{h}/device/power1_oem_info").read().strip()
    except OSError:
        continue
    for rot, chave in ((f"Module Power Socket {soq}", "mod"), (f"Grace Power Socket {soq}", "grace"),
                       (f"CPU Power Socket {soq}", "cpu"), (f"SysIO Power Socket {soq}", "sysio"),
                       (f"Module Power Socket {soq_out}", "mod_out")):
        if oem == rot:
            med[chave] = os.open(f"{h}/device/power1_average", os.O_RDONLY)
nv.nvmlInit()
hg = nv.nvmlDeviceGetHandleByIndex(0)
FI = getattr(nv, "NVML_FI_DEV_POWER_INSTANT", 186)
ESC_GPU, ESC_MOD = getattr(nv, "NVML_POWER_SCOPE_GPU", 0), getattr(nv, "NVML_POWER_SCOPE_MODULE", 1)
motivos = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons


def temps():
    zonas = sorted(glob.glob("/sys/class/thermal/thermal_zone*/temp"), key=lambda p: int(p.split("zone")[1].split("/")[0]))
    with open(os.path.join(saida, f"{nome}_temps.jsonl"), "w", buffering=1) as f:
        while not pare.is_set():
            t = time.time()
            v = []
            for z in zonas:
                try:
                    v.append(int(open(z).read()) / 1000)
                except OSError:
                    v.append(None)
            f.write(json.dumps(dict(t=round(t, 3), z=v)) + "\n")
            pare.wait(0.5)


threading.Thread(target=temps, daemon=True).start()
with open(os.path.join(saida, f"{nome}_amostras.jsonl"), "w", buffering=1) as f:
    prox, i = time.time(), 0
    while not pare.is_set():
        i += 1
        if parar and i % 25 == 0 and os.path.exists(parar):
            break
        t = time.time()
        r = {"t": round(t, 3)}
        for k, fd in med.items():
            r[k] = round(int(os.pread(fd, 32, 0)) / 1e6, 1)
        try:
            v = nv.nvmlDeviceGetFieldValues(hg, [(FI, ESC_GPU), (FI, ESC_MOD)])
            r["gpu"] = round(v[0].value.uiVal / 1000, 1) if v[0].nvmlReturn == 0 else None
            r["mod_nvml"] = round(v[1].value.uiVal / 1000, 1) if v[1].nvmlReturn == 0 else None
        except nv.NVMLError:
            r["gpu"] = round(nv.nvmlDeviceGetPowerUsage(hg) / 1000, 1)
        r["sm"] = nv.nvmlDeviceGetClockInfo(hg, nv.NVML_CLOCK_SM)
        r["mot"] = int(motivos(hg))
        r["tgpu"] = nv.nvmlDeviceGetTemperature(hg, nv.NVML_TEMPERATURE_GPU)
        r["util"] = nv.nvmlDeviceGetUtilizationRates(hg).gpu
        f.write(json.dumps(r) + "\n")
        prox += ms
        pare.wait(max(0.0, prox - time.time()))
pare.set()
