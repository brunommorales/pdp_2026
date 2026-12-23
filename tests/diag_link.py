"""Diagnostico do caminho GPU-GPU dentro do no (2 GPUs, filas *_dev).

    torchrun --standalone --nproc_per_node 2 diag_link.py

Mesmo container e mesmos padroes de NCCL do treino (nenhuma variavel NCCL_* alem do log).
Mede: (1) acesso P2P e copia direta GPU0 -> GPU1; (2) all-reduce em fp32 nos tamanhos
que o DDP usa: baldes de 25 MB e o gradiente inteiro de cada modelo
(InceptionV3 21,8 M parametros = 87 MB; CvT-13 19,6 M = 78 MB; ViT-S/14 reg4 ~22 M = 88 MB).
Com NCCL_DEBUG=INFO o log mostra o transporte escolhido (P2P/CUMEM, NVLS, SHM, NET).
"""
import os
import time

import torch
import torch.distributed as dist

MB = 1 << 20


def cronometra(fn, it=20, aquec=5):
    for _ in range(aquec):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / it


def main():
    # GPU fixada ANTES do init e passada ao barrier (como no motor, train_pt.py): sem isso o
    # barrier usa a GPU rank % n_gpus_do_no, que difere da LOCAL_RANK em 2 nos x 1 GPU
    # (rank 1 -> cuda:1) e o all-reduce seguinte trava esperando um 2o comunicador
    # (job 792710/792711, 15/11/2026: 10 min de espera e estouro do tempo do job).
    lr = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(lr)
    dist.init_process_group("nccl")
    r, n = dist.get_rank(), dist.get_world_size()
    if r == 0:
        print(f"[diag] torch {torch.__version__}  NCCL {'.'.join(map(str, torch.cuda.nccl.version()))}  "
              f"GPUs visiveis {torch.cuda.device_count()}: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")
        if torch.cuda.device_count() >= 2:
            print(f"[diag] acesso P2P 0->1: {torch.cuda.can_device_access_peer(0, 1)}  1->0: {torch.cuda.can_device_access_peer(1, 0)}")
            a = torch.empty(256 * MB, dtype=torch.uint8, device="cuda:0")
            b = torch.empty(256 * MB, dtype=torch.uint8, device="cuda:1")
            t = cronometra(lambda: b.copy_(a, non_blocking=True))
            print(f"[diag] copia direta GPU0 -> GPU1 (256 MB): {256 * MB / t / 1e9:.1f} GB/s")
            h = torch.empty(256 * MB, dtype=torch.uint8, pin_memory=True)
            t = cronometra(lambda: a.copy_(h, non_blocking=True))
            print(f"[diag] copia host fixado -> GPU0 (256 MB): {256 * MB / t / 1e9:.1f} GB/s (referencia)")
    dist.barrier(device_ids=[lr])
    tamanhos = [("1 MB", 1 * MB), ("25 MB (balde DDP)", 25 * MB), ("78 MB (grad CvT-13)", 19_600_000 * 4),
                ("87 MB (grad InceptionV3)", 21_800_000 * 4), ("88 MB (grad ViT-S)", 22_000_000 * 4), ("256 MB", 256 * MB)]
    if r == 0:
        print(f"[diag] all-reduce fp32, {n} GPUs (busbw = algbw x 2(n-1)/n)")
        print(f"[diag] {'tamanho':26s} {'tempo ms':>9s} {'algbw GB/s':>11s} {'busbw GB/s':>11s}")
    for nome, nbytes in tamanhos:
        x = torch.ones(nbytes // 4, dtype=torch.float32, device="cuda")
        t = cronometra(lambda: dist.all_reduce(x))
        alg = nbytes / t / 1e9
        if r == 0:
            print(f"[diag] {nome:26s} {t * 1e3:9.2f} {alg:11.1f} {alg * 2 * (n - 1) / n:11.1f}")
        del x
    dist.barrier(device_ids=[lr])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
