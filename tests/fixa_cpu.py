"""Roda o motor (v2/engine/train_pt.py) SEM MUDANCA, opcionalmente prendendo cada processo
do DDP aos nucleos da CPU ligada a GPU dele. Usado pelo teste do rank 0 (v2/tests/rank0.srm).

    torchrun ... /v2/tests/fixa_cpu.py <argumentos do train_pt.py>

HCPA_BIND=1        prende o processo do LOCAL_RANK k aos nucleos permitidos pelo Slurm que
                   ficam no no NUMA HCPA_BIND_NUMA[k] (a CPU Grace/soquete da GPU dele); a
                   memoria do processo segue a CPU (politica de primeiro toque do Linux).
                   Se nenhum nucleo permitido estiver naquele no, divide os permitidos em
                   partes iguais e avisa.
HCPA_BIND=0/vazio  nao mexe em nada (braco de controle: mesmo caminho, sem fixar).
HCPA_BIND_NUMA     "n0,n1,..." = no NUMA da CPU de cada GPU, na ordem de CUDA_VISIBLE_DEVICES
                   (calculado fora do container pelo rank0.srm).
A afinidade e aplicada antes de importar torch: todas as threads (principal, autograd,
produtor de lotes, OpenMP, NCCL) herdam.
"""
import os
import runpy
import sys

MOTOR = "/v2/engine/train_pt.py"


def le_lista(txt):
    s = set()
    for parte in txt.strip().split(","):
        if parte:
            a, _, b = parte.partition("-")
            s.update(range(int(a), int(b or a) + 1))
    return s


def comprime(nums):
    nums, out = sorted(nums), []
    for n in nums:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ",".join(f"{a}-{b}" if a != b else f"{a}" for a, b in out)


def main():
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    nl = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    perm = sorted(os.sched_getaffinity(0))
    msg = f"[fixa_cpu] local_rank {lr} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')} " \
          f"permitidos {len(perm)} ({comprime(perm)})"
    if os.environ.get("HCPA_BIND", "0") == "1":
        numa = [x.strip() for x in os.environ.get("HCPA_BIND_NUMA", "").split(",") if x.strip()]
        alvo, origem = set(), ""
        if lr < len(numa) and numa[lr].isdigit():
            try:
                with open(f"/sys/devices/system/node/node{numa[lr]}/cpulist") as fh:
                    alvo = le_lista(fh.read()) & set(perm)
                origem = f"no NUMA {numa[lr]}"
            except OSError:
                pass
        if not alvo:
            k = max(1, len(perm) // max(1, nl))
            alvo = set(perm[lr * k:(lr + 1) * k])
            origem = "AVISO: nenhum nucleo permitido no no da GPU -> divisao em partes iguais"
        os.sched_setaffinity(0, alvo)
        msg += f" -> fixado em {len(alvo)} nucleos ({comprime(alvo)}; {origem})"
    else:
        msg += " -> sem fixar (controle)"
    print(msg, flush=True)
    sys.argv = [MOTOR] + sys.argv[1:]
    runpy.run_path(MOTOR, run_name="__main__")


if __name__ == "__main__":
    main()
