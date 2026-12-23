"""Sonda do clock REAL da CPU: um laco de Python puro preso ao nucleo HCPA_NUCLEO conta os ciclos de processador que ele
mesmo executa (contador de hardware via perf_event_open, so modo usuario) e o tempo de CPU da thread; a cada ~10 ms,
clock efetivo = ciclos / tempo de CPU. Nao depende de scaling_cur_freq (que, na Grace, passa do maximo de 3,38 GHz e
fica parado quando o nucleo nao recebe o tick).
    HCPA_NUCLEO=11 HCPA_SEG=8 HCPA_NOME=x HCPA_SAIDA=dir python3 ciclos.py
Saida: <dir>/<nome>.json com a serie (t_ms, GHz, milhoes de iteracoes/s) e o resumo.
"""
import ctypes
import json
import os
import platform
import statistics as st
import struct
import time

NR = {"aarch64": 241, "x86_64": 298}[platform.machine()]
libc = ctypes.CDLL(None, use_errno=True)


def abre_ciclos():
    attr = bytearray(112)                       # PERF_ATTR_SIZE_VER5
    struct.pack_into("IIQ", attr, 0, 0, 112, 0)  # PERF_TYPE_HARDWARE, tamanho, PERF_COUNT_HW_CPU_CYCLES
    struct.pack_into("Q", attr, 32, 1 | 2)                 # read_format: TOTAL_TIME_ENABLED | TOTAL_TIME_RUNNING
    struct.pack_into("Q", attr, 40, (1 << 5) | (1 << 6))   # exclude_kernel | exclude_hv
    buf = ctypes.create_string_buffer(bytes(attr), 112)
    fd = libc.syscall(NR, buf, 0, -1, -1, 0)    # esta thread, qualquer CPU
    if fd < 0:
        raise OSError(ctypes.get_errno(), "perf_event_open")
    return fd


def le(fd):
    """(ciclos, tempo habilitado, tempo em que o contador esteve de fato no PMU)"""
    return struct.unpack("QQQ", os.read(fd, 24))


def main():
    nuc = int(os.environ["HCPA_NUCLEO"])
    os.sched_setaffinity(0, {nuc})
    seg = float(os.environ.get("HCPA_SEG", "8"))
    nome = os.environ.get("HCPA_NOME", "ciclos")
    fd = abre_ciclos()
    serie, x, it, descartes = [], 1, 0, 0
    t0 = tp = time.perf_counter()
    e0 = time.time()                            # alinha a serie com outros amostradores (epoch)
    cp, ttp, itp = le(fd), time.thread_time_ns(), 0
    while True:
        for _ in range(500):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        it += 500
        t = time.perf_counter()
        if t - tp >= 0.01:
            c, tt = le(fd), time.thread_time_ns()
            de, dr = c[1] - cp[1], c[2] - cp[2]
            if tt > ttp and de > 0 and dr >= 0.99 * de:      # so janelas com o contador no PMU o tempo todo
                serie.append((round((t - t0) * 1e3, 1), round((c[0] - cp[0]) / (tt - ttp), 4), round((it - itp) / (t - tp) / 1e6, 4)))
            else:
                descartes += 1
            cp, ttp, itp, tp = c, tt, it, t
            if t - t0 >= seg:
                break
    g = sorted(s[1] for s in serie)
    v = [s[2] for s in serie]
    r = dict(nome=nome, nucleo=nuc, amostras=len(serie), ghz_mediana=round(st.median(g), 3), ghz_p05=round(g[len(g) // 20], 3),
             ghz_min=round(g[0], 3), ghz_max=round(g[-1], 3), frac_abaixo_2_6=round(sum(x < 2.6 for x in g) / len(g), 3),
             mit_s_mediana=round(st.median(v), 3), janelas_descartadas=descartes, t0_epoch=e0)
    print("[ciclos]", json.dumps(r), flush=True)
    json.dump(dict(r, serie=serie), open(os.path.join(os.environ.get("HCPA_SAIDA", "/tmp"), f"{nome}.json"), "w"))


if __name__ == "__main__":
    main()
