"""Lancador TensorFlow: UM processo por GPU, como o torchrun faz no PyTorch.

Uso (um por no):
  python3 tf_launch.py --nproc G --node_rank R --hosts ip0,ip1 --base_port P -- train_tf.py <args>

Cada filho recebe LOCAL_RANK, RANK, WORLD_SIZE, LOCAL_WORLD_SIZE e (se WORLD_SIZE>1)
TF_CONFIG com um worker por GPU do job inteiro. CUDA_VISIBLE_DEVICES NAO e
reduzido por filho: o filho escolhe a sua GPU com tf.config.set_visible_devices,
e o rank local 0 continua enxergando todas as GPUs do no no NVML para medir a
energia do no inteiro. Se um filho morre, os irmaos sao terminados (mesmo
comportamento do torchrun), para o job nao ficar pendurado num coletivo.
"""
import json
import os
import signal
import subprocess
import sys
import time


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit(__doc__)
    cut = argv.index("--")
    own, cmd = argv[:cut], argv[cut + 1:]
    opts = dict(zip(own[0::2], own[1::2]))
    g = int(opts["--nproc"])
    r = int(opts.get("--node_rank", "0"))
    hosts = [h for h in opts.get("--hosts", "127.0.0.1").split(",") if h]
    port = int(opts.get("--base_port", "23456"))
    world = g * len(hosts)
    workers = [f"{h}:{port + i}" for h in hosts for i in range(g)]
    procs = []
    for lr in range(g):
        rank = r * g + lr
        env = dict(os.environ, LOCAL_RANK=str(lr), RANK=str(rank), WORLD_SIZE=str(world),
                   LOCAL_WORLD_SIZE=str(g))
        # Cache persistente do XLA POR PROCESSO: os g processos do no gravando e lendo as
        # mesmas entradas ao mesmo tempo geravam "Error parsing XlaSerializedCacheEntry"
        # (smoke 4 GPUs, 10/11/2026) e o cache perdia o efeito.
        xf = env.get("TF_XLA_FLAGS", "")
        chave = "--tf_xla_persistent_cache_directory="
        if chave in xf:
            partes = []
            for tok in xf.split():
                if tok.startswith(chave):
                    d = tok[len(chave):].rstrip("/") + f"/lr{lr}"
                    os.makedirs(d, exist_ok=True)
                    tok = chave + d
                partes.append(tok)
            env["TF_XLA_FLAGS"] = " ".join(partes)
        if world > 1:
            env["TF_CONFIG"] = json.dumps({"cluster": {"worker": workers},
                                           "task": {"type": "worker", "index": rank}})
        else:
            env.pop("TF_CONFIG", None)
        procs.append(subprocess.Popen([sys.executable] + cmd, env=env))

    def kill_all(sig=signal.SIGTERM):
        for p in procs:
            if p.poll() is None:
                try:
                    p.send_signal(sig)
                except Exception:
                    pass

    signal.signal(signal.SIGTERM, lambda *_: (kill_all(), sys.exit(143)))
    rc_final = 0
    while True:
        alive = 0
        for p in procs:
            rc = p.poll()
            if rc is None:
                alive += 1
            elif rc != 0:
                print(f"[tf_launch] filho pid={p.pid} saiu com {rc}; terminando os demais", flush=True)
                kill_all()
                time.sleep(5)
                kill_all(signal.SIGKILL)
                sys.exit(rc)
        if not alive:
            break
        time.sleep(1.0)
    sys.exit(rc_final)


if __name__ == "__main__":
    main()
