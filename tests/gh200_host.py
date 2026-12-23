"""Diagnostico do lado do host no PyTorch compilado + DDP (GH200 x H100), com dados sinteticos.

Reproduz o passo de treino do motor (v2/engine/train_pt.py: aumento na GPU, autocast BF16, torch.compile,
DDP, norma global, AdamW fundido) sem o caminho de dados (o lote uint8 ja esta na GPU) e sem telemetria,
e mede POR PROCESSO e POR PASSO:
  host_ms    tempo de CPU para disparar o passo (da entrada ao retorno do opt.step, sem sincronizar)
  folga_ms   tempo parado esperando a GPU terminar o passo k-2 (profundidade 2: folga do host)
  passo_ms   periodo do passo na GPU (eventos CUDA entre fins de passos)
e, na janela medida, para cada thread do processo: CPU (schedstat), espera na fila do escalonador,
trocas de contexto involuntarias e o nucleo onde estava; e o mapa NUMA das paginas por arquivo
(/proc/self/numa_maps): em qual Grace/soquete estao as paginas das bibliotecas que o processo executa.

  torchrun --standalone --nproc_per_node N /v2/tests/gh200_host.py <argumentos do train_pt.py>
  HCPA_MODO   ctrl (como a bateria) | noopt (optimize_ddp=False) | bucket (bucket_cap_mb=256)
              | ca (autograd compilado + optimize_ddp="python_reducer")
  HCPA_MICRO=1  so o microteste de host (laco Python, despacho de operacoes pequenas na GPU)
  HCPA_SAIDA  pasta dos JSON (um por processo); HCPA_NOME rotulo do braco
  HCPA_AQUECE / HCPA_PASSOS  passos de aquecimento / medidos (padrao 40 / 120)
"""
import json
import os
import re
import statistics as st
import sys
import time

sys.path.insert(0, "/v2/engine")

MODO = os.environ.get("HCPA_MODO", "ctrl").strip() or "ctrl"
SAIDA = os.environ.get("HCPA_SAIDA", "/cc/tmp/gh200_host")
NOME = os.environ.get("HCPA_NOME", MODO)


# ------------------------------------------------------------------ medidas do sistema
def no_dos_cpus():
    mapa = {}
    base = "/sys/devices/system/node"
    for d in os.listdir(base):
        if d.startswith("node") and d[4:].isdigit():
            for parte in open(f"{base}/{d}/cpulist").read().strip().split(","):
                if not parte:
                    continue
                a, _, b = parte.partition("-")
                for c in range(int(a), int(b or a) + 1):
                    mapa[c] = int(d[4:])
    return mapa


CPU_NO = no_dos_cpus()


def threads():
    out = {}
    for tid in os.listdir("/proc/self/task"):
        try:
            comm = open(f"/proc/self/task/{tid}/comm").read().strip()
            run, wait, _ = map(int, open(f"/proc/self/task/{tid}/schedstat").read().split())
            s = open(f"/proc/self/task/{tid}/status").read()
            vol = int(re.search(r"\nvoluntary_ctxt_switches:\s+(\d+)", s).group(1))
            nvol = int(re.search(r"nonvoluntary_ctxt_switches:\s+(\d+)", s).group(1))
            cpu = int(open(f"/proc/self/task/{tid}/stat").read().rsplit(")", 1)[1].split()[36])
            out[tid] = (comm, run, wait, vol, nvol, cpu)
        except Exception:
            pass
    return out


def delta_threads(a, b, passos):
    """CPU e espera na fila por passo, por thread (agrupando threads de mesmo nome)."""
    grupos = {}
    for tid, (comm, run, wait, vol, nvol, cpu) in b.items():
        r0, w0, v0, n0 = (a[tid][1], a[tid][2], a[tid][3], a[tid][4]) if tid in a else (0, 0, 0, 0)
        g = grupos.setdefault(comm, dict(n=0, cpu_ms=0.0, fila_ms=0.0, vol=0, invol=0, nos=set()))
        g["n"] += 1
        g["cpu_ms"] += (run - r0) / 1e6 / passos
        g["fila_ms"] += (wait - w0) / 1e6 / passos
        g["vol"] += vol - v0
        g["invol"] += nvol - n0
        g["nos"].add(CPU_NO.get(cpu, -1))
    out = {k: dict(v, nos=sorted(v["nos"]), cpu_ms=round(v["cpu_ms"], 3), fila_ms=round(v["fila_ms"], 3))
           for k, v in grupos.items() if v["cpu_ms"] > 0.05 or v["fila_ms"] > 0.05}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["cpu_ms"]))


def mapa_numa():
    """Paginas por arquivo e por no NUMA (/proc/self/numa_maps)."""
    agg, kb = {}, {}
    for linha in open("/proc/self/numa_maps"):
        partes = linha.split()
        f = next((p[5:] for p in partes if p.startswith("file=")), None)
        if f:
            chave = os.path.basename(f)
        elif "heap" in partes or "anon=" in linha:
            chave = "[anonima]"
        elif "stack" in partes:
            chave = "[pilha]"
        else:
            chave = "[outra]"
        tam = next((int(p.split("=")[1]) for p in partes if p.startswith("kernelpagesize_kB=")), 4)
        for p in partes:
            m = re.match(r"N(\d+)=(\d+)$", p)
            if m:
                d = agg.setdefault(chave, {})
                d[int(m.group(1))] = d.get(int(m.group(1)), 0) + int(m.group(2)) * tam
        kb[chave] = tam
    tops = sorted(agg.items(), key=lambda kv: -sum(kv[1].values()))
    return {k: {f"N{n}": round(v / 1024, 1) for n, v in sorted(d.items())} for k, d in tops[:40]}  # MiB


def no_da_gpu(local_rank):
    try:
        import gpu_energy as ge
        hs = ge._resolve_all_local_handles()
        bus = ge._nvml.nvmlDeviceGetPciInfo(hs[local_rank % len(hs)]).busId
        bus = (bus.decode() if isinstance(bus, bytes) else bus).lower()[-12:]
        return bus, int(open(f"/sys/bus/pci/devices/{bus}/numa_node").read().strip())
    except Exception as e:  # noqa: BLE001
        return f"? ({e})", -1


def resumo(xs):
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    return dict(med=round(st.median(xs), 3), p10=round(q(0.10), 3), p90=round(q(0.90), 3),
                media=round(st.fmean(xs), 3))


# ------------------------------------------------------------------ microteste de host
def micro():
    import torch
    from common import pin_to_gpu_numa
    numa = pin_to_gpu_numa(0)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    t = time.perf_counter()
    s = 0
    for i in range(3_000_000):
        s += i
    py_ns = (time.perf_counter() - t) / 3e6 * 1e9
    a = torch.ones(1, device=dev)
    b = torch.ones(1, device=dev)
    c = torch.empty(1, device=dev)
    for _ in range(2000):
        torch.add(a, b, out=c)
    torch.cuda.synchronize()
    n = 20000
    t = time.perf_counter()
    for _ in range(n):
        torch.add(a, b, out=c)
    add_host = (time.perf_counter() - t) / n * 1e6
    torch.cuda.synchronize()
    add_total = (time.perf_counter() - t) / n * 1e6
    t = time.perf_counter()
    for _ in range(n):
        torch.cuda._sleep(1)
    sleep_host = (time.perf_counter() - t) / n * 1e6
    torch.cuda.synchronize()
    import numpy as np
    x = np.ones(64 * 2**20 // 8)
    y = np.empty_like(x)
    np.copyto(y, x)
    t = time.perf_counter()
    for _ in range(10):
        np.copyto(y, x)
    bw = 10 * 2 * x.nbytes / (time.perf_counter() - t) / 1e9
    bus, no_gpu = no_da_gpu(0)
    r = dict(nome=NOME, gpu_bus=bus, no_gpu=no_gpu, pin=numa, cpus_no=sorted({CPU_NO.get(c, -1) for c in os.sched_getaffinity(0)}),
             py_laco_ns=round(py_ns, 2), add_host_us=round(add_host, 3), add_total_us=round(add_total, 3),
             lancamento_host_us=round(sleep_host, 3), copia_mem_GBs=round(bw, 2), torch=torch.__version__)
    print("[micro]", json.dumps(r), flush=True)
    os.makedirs(SAIDA, exist_ok=True)
    json.dump(r, open(f"{SAIDA}/{NOME}.json", "w"), indent=1)


# ------------------------------------------------------------------ passo de treino
def treino():
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from common import build_parser, pin_to_gpu_numa
    from models_pt import build_model, param_groups
    from train_pt import GpuAugment

    args, _ = build_parser("pytorch").parse_known_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    lr_ = int(os.environ.get("LOCAL_RANK", "0"))
    dev = torch.device("cuda", lr_)
    torch.cuda.set_device(dev)
    usa_ddp = world > 1 or os.environ.get("HCPA_DDP1") == "1"   # DDP com 1 processo: custo do DDP sem par
    if usa_ddp:
        dist.init_process_group("nccl", device_id=dev)
    numa = pin_to_gpu_numa(lr_)
    bus, no_gpu = no_da_gpu(lr_)

    import torch._dynamo
    import torch._inductor.config as ic
    if MODO in ("noopt", "noopt_cpp"):
        torch._dynamo.config.optimize_ddp = False
    elif MODO == "ca":
        torch._dynamo.config.optimize_ddp = "python_reducer"
    if MODO in ("cpp", "noopt_cpp"):
        ic.cpp_wrapper = True            # codigo de host do Inductor em C++ (menos Python por kernel)
    if MODO == "cg":
        ic.triton.cudagraphs = True      # CUDA Graphs nas partes compiladas
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    bf16 = args.precision == "bf16"

    model = build_model(args).to(dev)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    groups = param_groups(model, args.weight_decay, args.layer_decay)
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, lr=1e-5, betas=(args.beta1, args.beta2), eps=args.eps,
                            weight_decay=args.weight_decay, fused=True)
    train_model = model
    if usa_ddp:
        kw = dict(device_ids=[lr_], find_unused_parameters=False, gradient_as_bucket_view=True)
        if MODO == "bucket":
            kw["bucket_cap_mb"] = 256
        if os.environ.get("HCPA_DDP_BCAST", "1") == "0":
            kw["broadcast_buffers"] = False      # nao reenvia os buffers (BatchNorm) do rank 0 a cada forward
        if os.environ.get("HCPA_DDP_STATIC") == "1":
            kw["static_graph"] = True
        train_model = torch.nn.parallel.DistributedDataParallel(model, **kw)
    if args.compile:
        train_model = torch.compile(train_model)
    aug = GpuAugment(args.model, args.aug_rot_deg, args.aug_color, args.seed * 1000 + rank, dev,
                     bool(args.channels_last))
    torch.manual_seed(args.seed * 7919 + rank)

    B, S = int(os.environ.get("HCPA_LOTE", "0") or 0) or args.batch_size, args.img_size
    g = torch.Generator(device=dev)
    g.manual_seed(1234 + rank)
    xu8 = torch.randint(0, 256, (B, S, S, 3), dtype=torch.uint8, device=dev, generator=g)
    y = (torch.rand(B, device=dev, generator=g) < 0.3).float()

    ca_ctx = None
    if MODO == "ca":
        from torch._dynamo import compiled_autograd

        def compilador(gm):
            # dynamic=False: o autograd compilado traca com formas simbolicas, e o view da atencao do CvT-13
            # falha com elas (ValueError: Cannot view a tensor ... as a tensor with shape (96, 101, 384))
            return torch.compile(gm, backend="inductor", fullgraph=True, dynamic=False)
        ca_ctx = lambda: compiled_autograd.enable(compilador)  # noqa: E731

    def passo():
        if MODO == "cg":
            torch.compiler.cudagraph_mark_step_begin()
        x = aug(xu8, train=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits = train_model(x)
        loss = F.binary_cross_entropy_with_logits(logits.float().squeeze(1), y)
        if ca_ctx is not None:
            with ca_ctx():
                loss.backward()
        else:
            loss.backward()
        grads = [p.grad for p in params if p.grad is not None]
        total = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        bad = ~torch.isfinite(total)
        opt.found_inf = bad.float()
        opt.grad_scale = torch.clamp(total / args.grad_clip, min=1.0) if args.grad_clip > 0 else None
        opt.step()
        opt.zero_grad(set_to_none=True)

    aquece = int(os.environ.get("HCPA_AQUECE", "40"))
    n = int(os.environ.get("HCPA_PASSOS", "120"))
    t0 = time.perf_counter()
    for _ in range(aquece):
        passo()
    torch.cuda.synchronize()
    t_aquece = time.perf_counter() - t0
    if world > 1:
        dist.barrier()
    torch.cuda.synchronize()

    if os.environ.get("HCPA_GC") == "0":       # coleta de lixo do Python congelada na janela medida
        import gc
        gc.collect()
        gc.freeze()
        gc.disable()

    def faltas():
        c = open("/proc/self/stat").read().rsplit(")", 1)[1].split()
        return int(c[7]), int(c[9])            # minflt, majflt (campos 10 e 12)

    def mapas():
        return sum(1 for _ in open("/proc/self/maps"))

    f0, m0 = faltas(), mapas()
    th0 = threads()
    host, folga, fins, inicios = [], [], [], []
    t_ini = time.perf_counter()
    for i in range(n):
        a = time.perf_counter()
        if i >= 2:
            fins[i - 2].synchronize()
        b = time.perf_counter()
        passo()
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        fins.append(e)
        c = time.perf_counter()
        folga.append((b - a) * 1e3)
        host.append((c - b) * 1e3)
        inicios.append(round((b - t_ini) * 1e3, 2))
    torch.cuda.synchronize()
    t_tot = time.perf_counter() - t_ini
    th1 = threads()
    f1, m1 = faltas(), mapas()
    gpu = [fins[i - 1].elapsed_time(fins[i]) for i in range(1, n)]

    r = dict(nome=NOME, modo=MODO, rank=rank, local_rank=lr_, world=world, modelo=args.model, lote=B,
             gpu_bus=bus, no_gpu=no_gpu, pin=numa,
             cpus_no=sorted({CPU_NO.get(c, -1) for c in os.sched_getaffinity(0)}),
             aquece_s=round(t_aquece, 1), passos=n, passo_ms=round(t_tot / n * 1e3, 3),
             img_s_total=round(B * world * n / t_tot, 1),
             host_ms=resumo(host[2:]), folga_ms=resumo(folga[2:]), gpu_periodo_ms=resumo(gpu[2:]),
             faltas_menores_por_passo=round((f1[0] - f0[0]) / n, 1), faltas_maiores=f1[1] - f0[1],
             mapas_ini_fim=[m0, m1], host_serie=[round(x, 2) for x in host], gpu_serie=[round(x, 2) for x in gpu],
             inicio_ms=inicios,
             ambiente={k: os.environ.get(k) for k in ("MALLOC_TRIM_THRESHOLD_", "MALLOC_MMAP_THRESHOLD_",
                                                      "MALLOC_TOP_PAD_", "PYTHONMALLOC", "LD_PRELOAD",
                                                      "GLIBC_TUNABLES", "HCPA_GC") if os.environ.get(k)},
             threads=delta_threads(th0, th1, n), numa_maps_MiB=mapa_numa(),
             torch=torch.__version__)
    os.makedirs(SAIDA, exist_ok=True)
    json.dump(r, open(f"{SAIDA}/{NOME}_r{rank}.json", "w"), indent=1)
    princ = r["threads"].get("python3", r["threads"].get("pt_main_thread", {}))
    aut = next((v for k, v in r["threads"].items() if k.startswith("pt_autograd")), {})
    print(f"[res] {NOME} rank {rank} gpu_no {no_gpu} cpus_no {r['cpus_no']} passo {r['passo_ms']:.1f} ms "
          f"img/s {r['img_s_total']:.0f} | host {r['host_ms']['med']:.1f} folga {r['folga_ms']['med']:.1f} "
          f"gpu {r['gpu_periodo_ms']['med']:.1f} | cpu princ {princ.get('cpu_ms', 0):.1f} fila {princ.get('fila_ms', 0):.2f} "
          f"| cpu autograd {aut.get('cpu_ms', 0):.1f} fila {aut.get('fila_ms', 0):.2f} "
          f"| host p90 {r['host_ms']['p90']:.1f} | faltas/passo {r['faltas_menores_por_passo']:.0f} "
          f"mapas {r['mapas_ini_fim'][0]}->{r['mapas_ini_fim'][1]}", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    if os.environ.get("HCPA_MICRO") == "1":
        micro()
    else:
        treino()
