"""Sonda do contador de energia NVML (itens 'Contador do GH200' e 'Resolucao temporal').

  1. periodo de atualizacao do contador (nvmlDeviceGetTotalEnergyConsumption);
  2. potencia com GPU ociosa e CPU ociosa;
  3. potencia com GPU ociosa e TODOS os nucleos da CPU em carga (laco ocupado);
  4. ociosa de novo.
Se o contador subir com carga SO na CPU, ele inclui a CPU (Grace) no GH200.
Rodar num no exclusivo:  v2/tools/incontainer.sh pt python3 /v2/tests/nvml_counter_probe.py
"""
import json
import multiprocessing as mp
import os
import socket
import subprocess
import time

import numpy as np
import pynvml as nv


def busy(stop_at):
    x = 0
    while time.time() < stop_at:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    return x


def window(h, seconds):
    e0, t0 = nv.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    p = []
    while time.perf_counter() - t0 < seconds:
        p.append(nv.nvmlDeviceGetPowerUsage(h) / 1000.0)
        time.sleep(0.1)
    e1, t1 = nv.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    return dict(counter_w=(e1 - e0) / 1000.0 / (t1 - t0), sampled_w=float(np.mean(p)))


def main():
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    name = nv.nvmlDeviceGetName(h)
    out = {"host": socket.gethostname(), "gpu": name if isinstance(name, str) else name.decode(),
           "power_limit_w": nv.nvmlDeviceGetPowerManagementLimit(h) / 1000.0, "ncpu": os.cpu_count()}
    try:
        out["nvidia_smi_power"] = subprocess.run(["nvidia-smi", "-q", "-d", "POWER", "-i", "0"],
                                                 capture_output=True, text=True).stdout
    except Exception as exc:
        out["nvidia_smi_power"] = repr(exc)
    # 1) resolucao do contador
    ts, last = [], nv.nvmlDeviceGetTotalEnergyConsumption(h)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 3.0:
        e = nv.nvmlDeviceGetTotalEnergyConsumption(h)
        if e != last:
            ts.append(time.perf_counter()); last = e
    d = np.diff(ts) * 1000 if len(ts) > 2 else np.array([np.nan])
    out["counter_update_ms"] = dict(median=float(np.median(d)), p10=float(np.percentile(d, 10)),
                                    p90=float(np.percentile(d, 90)), n=int(len(d)))
    # 2-4) GPU ociosa; CPU ociosa -> CPU em carga -> ociosa
    time.sleep(5)
    out["idle_1"] = window(h, 20)
    cpus = sorted(os.sched_getaffinity(0))
    out["cpus_affinity"] = f"{len(cpus)} cpus: {cpus[0]}..{cpus[-1]}"
    try:
        bus = nv.nvmlDeviceGetPciInfo(h).busId
        bus = (bus.decode() if isinstance(bus, bytes) else bus).lower()
        bus = bus[-12:] if len(bus) > 12 else bus
        out["gpu_numa_node"] = open(f"/sys/bus/pci/devices/{bus}/numa_node").read().strip()
    except Exception as exc:
        out["gpu_numa_node"] = repr(exc)
    n = len(cpus)
    stop = time.time() + 22
    with mp.get_context("fork").Pool(n) as pool:
        r = pool.map_async(busy, [stop] * n)
        time.sleep(1.0)
        out["cpu_load_all_cores"] = window(h, 20)
        r.get()
    time.sleep(5)
    out["idle_2"] = window(h, 20)
    delta = out["cpu_load_all_cores"]["counter_w"] - (out["idle_1"]["counter_w"] + out["idle_2"]["counter_w"]) / 2
    out["delta_cpu_load_w"] = delta
    out["veredito"] = ("contador INCLUI a CPU (sobe com carga so na CPU)" if delta > 15
                       else "contador NAO inclui a CPU (estavel com carga so na CPU)")
    print(json.dumps({k: v for k, v in out.items() if k != "nvidia_smi_power"}, indent=2))
    print(out["nvidia_smi_power"])
    dst = os.environ.get("PROBE_OUT")
    if dst:
        with open(dst, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
