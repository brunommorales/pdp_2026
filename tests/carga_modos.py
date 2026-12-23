"""Carga na GPU com perfis diferentes de potencia, para separar "GPU ativa" de "GPU gastando energia" no achado do
clock da Grace (v2/tests/gh200_energia.srm).
  HCPA_MODO  matmul   BF16 8192^3 sem parar (a mesma carga de carga_gpu.py)
             duty50   matmul em 50% de cada janela de 100 ms; duty25: em 25%
             espera   kernel que so gira no relogio da GPU (torch.cuda._sleep): GPU 100% ocupada, quase sem potencia
             copia    copias CPU <-> GPU pela NVLink-C2C (1 GiB fixado na memoria da Grace do processo)
             contexto abre o contexto CUDA e aloca memoria na GPU, mas nao dispara nenhum kernel
             pulso    kernel de espera durante HCPA_DUTY (0-1) de cada janela de HCPA_PERIODO_MS ms (padrao 100)
Prepara tudo, espera ate HCPA_INICIO (epoch) e trabalha HCPA_SEG segundos; imprime [carga] com inicio e fim (epoch).
"""
import json
import os
import time

import torch

modo = os.environ.get("HCPA_MODO", "matmul")
seg = float(os.environ.get("HCPA_SEG", "10"))
inicio = float(os.environ.get("HCPA_INICIO", "0"))
dev = torch.device("cuda", 0)
duty = {"duty25": 0.25, "duty50": 0.5}.get(modo, 1.0)
periodo = float(os.environ.get("HCPA_PERIODO_MS", "100")) / 1000
if modo == "pulso":
    duty = float(os.environ["HCPA_DUTY"])
if modo in ("matmul", "duty25", "duty50"):
    a = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    c = a @ b
elif modo == "copia":
    nb = 1 << 30
    h = torch.empty(nb, dtype=torch.uint8, pin_memory=True)
    h.fill_(1)
    g = torch.empty(nb, dtype=torch.uint8, device=dev)
    g.copy_(h)
elif modo in ("espera", "pulso", "contexto"):
    x = torch.zeros(1 << 20, device=dev)
    torch.cuda._sleep(1000)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3):                         # calibra: ciclos do kernel de espera por ms com a GPU ja acordada
        e0.record(); torch.cuda._sleep(100_000_000); e1.record(); torch.cuda.synchronize()
    ciclos_ms = 100_000_000 / e0.elapsed_time(e1)
    print(f"[carga] calibracao: {ciclos_ms / 1e3:.0f} MHz", flush=True)
else:
    raise SystemExit(f"modo invalido: {modo}")
torch.cuda.synchronize()
while time.time() < inicio:
    time.sleep(0.002)
t0, n = time.time(), 0
while time.time() - t0 < seg:
    if modo == "contexto":
        time.sleep(0.05)
    elif modo == "pulso":
        jan = time.time()
        torch.cuda._sleep(int(ciclos_ms * periodo * 1000 * duty))
        torch.cuda.synchronize()
        n += 1
        resto = periodo - (time.time() - jan)
        if resto > 0:
            time.sleep(resto)
    elif modo == "espera":
        torch.cuda._sleep(50_000_000)          # ~25 ms no clock maximo da GPU
        n += 1
        if n % 4 == 0:
            torch.cuda.synchronize()
    elif modo == "copia":
        g.copy_(h, non_blocking=True)
        h.copy_(g, non_blocking=True)
        torch.cuda.synchronize()
        n += 1
    else:
        jan = time.time()
        while time.time() - jan < 0.1 * duty:
            for _ in range(4):
                c = a @ b
            torch.cuda.synchronize()
            n += 4
        resto = 0.1 - (time.time() - jan)
        if duty < 1 and resto > 0:
            time.sleep(resto)
torch.cuda.synchronize()
print("[carga] " + json.dumps(dict(modo=modo, inicio=t0, fim=time.time(), n=n)), flush=True)
