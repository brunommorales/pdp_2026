"""Resume os JSON de v2/tests/gh200_host.py (um por processo) de um ou mais jobs.
    python3 resume_gh200_host.py v2/results/gh200_host/<job> [<job> ...]
"""
import glob
import json
import os
import sys

LIBS = ("libtorch_cpu", "libtorch_cuda", "libtorch_python", "libcuda.so", "libpython", "python3", "libnccl",
        "libc10", "libcudart", "libcupti")

for pasta in sys.argv[1:]:
    print(f"\n######## {os.path.basename(pasta.rstrip('/'))}")
    cab = os.path.join(pasta, "cabecalho.txt")
    if os.path.exists(cab):
        print("".join(l for l in open(cab) if l.startswith(("==", "   gpu", "   node", "Model name", "NUMA node"))))
    micros = sorted(glob.glob(os.path.join(pasta, "micro_*.json")))
    if micros:
        print("microteste (por GPU, processo preso a Grace/soquete da GPU):")
        print(f"  {'braco':9s} {'no':>3s} {'laco Python ns':>15s} {'despacho add us':>16s} {'lancamento us':>14s} {'copia GB/s':>11s}")
        for f in micros:
            r = json.load(open(f))
            print(f"  {r['nome']:9s} {r['no_gpu']:>3} {r['py_laco_ns']:15.1f} {r['add_host_us']:16.2f} "
                  f"{r['lancamento_host_us']:14.2f} {r['copia_mem_GBs']:11.1f}")
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(pasta, "*_r*.json")))]
    if not rs:
        continue
    print("treino (mediana por passo, ms; cpu/fila por passo; local = paginas das bibliotecas no no da propria GPU):")
    print(f"  {'braco':10s} {'rk':>2s} {'noG':>3s} {'passo':>6s} {'img/s':>6s} {'host':>6s} {'folga':>6s} {'gpu':>6s} "
          f"{'cpuPrin':>7s} {'filaP':>6s} {'cpuAut':>6s} {'filaA':>6s} {'invol':>6s} {'local%':>6s}  threads mais ocupadas")
    for r in rs:
        th = r["threads"]
        pr = th.get("python3", th.get("pt_main_thread", {}))
        au = next((v for k, v in th.items() if k.startswith("pt_autograd")), {})
        inv = sum(v["invol"] for v in th.values()) / r["passos"]
        tot = loc = 0.0
        for nome, nos in r["numa_maps_MiB"].items():
            if any(l in nome for l in LIBS):
                tot += sum(nos.values())
                loc += nos.get(f"N{r['no_gpu']}", 0.0)
        top = ", ".join(f"{k}:{v['cpu_ms']:.1f}" for k, v in list(th.items())[:4])
        print(f"  {r['nome']:10s} {r['rank']:2d} {r['no_gpu']:3d} {r['passo_ms']:6.1f} {r['img_s_total']:6.0f} "
              f"{r['host_ms']['med']:6.1f} {r['folga_ms']['med']:6.1f} {r['gpu_periodo_ms']['med']:6.1f} "
              f"{pr.get('cpu_ms', 0):7.1f} {pr.get('fila_ms', 0):6.2f} {au.get('cpu_ms', 0):6.1f} {au.get('fila_ms', 0):6.2f} "
              f"{inv:6.1f} {100 * loc / tot if tot else 0:6.0f}  {top}")
