"""Mantem uma GPU ocupada por HCPA_SEG segundos com multiplicacoes grandes em BF16 (poucos disparos por segundo),
para ver se a atividade da GPU desacelera a CPU do mesmo modulo GH200. Imprime a potencia media da carga."""
import os
import time
import torch
seg = float(os.environ.get("HCPA_SEG", "20"))
dev = torch.device("cuda", 0)
a = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
b = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
torch.cuda.synchronize()
t0, n = time.perf_counter(), 0
while time.perf_counter() - t0 < seg:
    for _ in range(20):
        c = a @ b
    torch.cuda.synchronize()
    n += 20
print(f"[carga] {n} matmul 8192^3 em {time.perf_counter() - t0:.1f} s", flush=True)
