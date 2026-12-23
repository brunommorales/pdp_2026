"""Roda o motor (v2/engine/train_pt.py) SEM MUDANCA, com UMA mitigacao do gargalo de host da GH200
no PyTorch compilado + DDP. Usado por v2/tests/mitiga.srm.

    torchrun ... /v2/tests/mitiga.py <argumentos do train_pt.py>

HCPA_MITIGA (uma por execucao):
  (vazio)     controle: nada muda
  noopt       torch._dynamo.config.optimize_ddp = False  (sem dividir o grafo nos baldes do DDP)
  bucket      DDP com bucket_cap_mb = 256 (um balde so: um pedaco de grafo no backward)
  cudagraphs  torch._inductor.config.triton.cudagraphs = True (reduz o lancamento de kernels pela CPU)
  membind     reexecuta o processo sob numactl --cpunodebind=N --membind=N, N = no NUMA da GPU dele
              (HCPA_BIND_NUMA: lista na ordem de CUDA_VISIBLE_DEVICES, calculada fora do container)
"""
import os
import runpy
import sys

MOTOR = "/v2/engine/train_pt.py"


def main():
    modo = os.environ.get("HCPA_MITIGA", "").strip()
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    if modo == "membind" and not os.environ.get("_HCPA_MEMBIND_OK"):
        numa = [x.strip() for x in os.environ.get("HCPA_BIND_NUMA", "").split(",") if x.strip()]
        if lr < len(numa) and numa[lr].isdigit():
            os.environ["_HCPA_MEMBIND_OK"] = "1"
            n = numa[lr]
            print(f"[mitiga] local_rank {lr}: numactl --cpunodebind={n} --membind={n}", flush=True)
            os.execvp("numactl", ["numactl", f"--cpunodebind={n}", f"--membind={n}", sys.executable,
                                  os.path.abspath(__file__)] + sys.argv[1:])
        print(f"[mitiga] AVISO local_rank {lr}: sem no NUMA para membind; segue sem", flush=True)
    import torch  # noqa: E402
    if modo == "noopt":
        import torch._dynamo
        torch._dynamo.config.optimize_ddp = False
    elif modo == "cudagraphs":
        import torch._inductor.config as ic
        ic.triton.cudagraphs = True
    elif modo == "bucket":
        D = torch.nn.parallel.DistributedDataParallel
        orig = D.__init__

        def init(self, *a, **k):
            k.setdefault("bucket_cap_mb", 256)
            return orig(self, *a, **k)
        D.__init__ = init
    print(f"[mitiga] local_rank {lr} modo={modo or 'controle'}", flush=True)
    sys.argv = [MOTOR] + sys.argv[1:]
    runpy.run_path(MOTOR, run_name="__main__")


if __name__ == "__main__":
    main()
