"""Roda o motor (v2/engine/train_pt.py) SEM MUDANCA no codigo, com a correcao do custo de host do DDP compilado
encontrada no diagnostico do GH200 (v2/results/gh200_host/ACHADOS.md):
  - torch._dynamo.config.optimize_ddp = False   (o grafo compilado nao e dividido nos baldes do DDP)
  - DistributedDataParallel(broadcast_buffers=False)  (os buffers do BatchNorm nao sao reenviados a cada forward;
    o motor ja tira a MEDIA deles entre as GPUs antes de cada avaliacao, em sync_buffers)
HCPA_CORRIGE=0 desliga a correcao (controle, identico ao motor).

    torchrun ... /v2/tests/corrige.py <argumentos do train_pt.py>
"""
import os
import runpy
import sys

MOTOR = "/v2/engine/train_pt.py"


def main():
    liga = os.environ.get("HCPA_CORRIGE", "1") == "1"
    import torch
    if liga:
        import torch._dynamo
        torch._dynamo.config.optimize_ddp = False
        D = torch.nn.parallel.DistributedDataParallel
        orig = D.__init__

        def init(self, *a, **k):
            k["broadcast_buffers"] = False
            return orig(self, *a, **k)
        D.__init__ = init
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        print(f"[corrige] {'optimize_ddp=False + broadcast_buffers=False' if liga else 'controle (motor sem mudanca)'}",
              flush=True)
    sys.argv = [MOTOR] + sys.argv[1:]
    runpy.run_path(MOTOR, run_name="__main__")


if __name__ == "__main__":
    main()
