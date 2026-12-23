"""Receita comum da bateria v2 -- tudo que NAO depende do framework.

Os dois motores (train_pt.py e train_tf.py) importam daqui o escalonador de LR,
a geometria da epoca, o amostrador, as metricas clinicas e a escrita do CSV.
Ter uma unica implementacao e o que garante o nivelamento entre frameworks: a
mesma semente produz a MESMA ordem de imagens, a mesma curva de LR por passo e
as mesmas metricas, em PyTorch e em TensorFlow.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
import time
from pathlib import Path

import numpy as np

# Imagens por epoca sao multiplo de batch*LCM_SCALES. Como 24 e divisivel por
# 1, 2, 3, 4, 6, 8, 12 e 24, o numero de imagens por epoca e IDENTICO em todas
# essas escalas (HCPA: 9.216; DDR/EyePACS: 59.904). Antes, 1 GPU via 9.312 e
# 2-8 GPUs 9.216, o que inflava ~1% o speedup no HCPA.
LCM_SCALES = 24


# --------------------------------------------------------------------- args --
def _env(name, default):
    v = os.environ.get(name)
    return default if v in (None, "") else v


def build_parser(framework: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"HCPA v2 -- motor {framework}")
    a = p.add_argument
    a("--approach", required=True)
    a("--model", required=True, help="effnetv2s | cvt13 | retfound")
    a("--data_dir", required=True, help="diretorio com os TFRecords")
    a("--dataset", default="all-tfrec-v2")
    a("--results_dir", required=True)
    a("--cache_dir", default=_env("HCPA_CACHE_DIR", "/tmp/hcpa_cache"),
      help="cache local (no) das imagens decodificadas")
    a("--run_id", type=int, default=0)
    a("--seed", type=int, default=42)
    a("--epochs", type=int, default=200)
    a("--batch_size", type=int, default=96, help="batch POR GPU")
    a("--img_size", type=int, default=299)
    a("--precision", choices=("fp32", "bf16"), default="fp32",
      help="fp32 (TF32 liberado) | bf16 = AMP BF16 com pesos mestres FP32")
    a("--compile", type=int, default=0, help="torch.compile / XLA jit_compile")
    a("--channels_last", type=int, default=0)
    # otimizacao (nivelada)
    a("--base_lr", type=float, required=True,
      help="LR de pico para o lote global de referencia (= batch_size, 1 GPU)")
    a("--lr_scale", default=_env("HCPA_LR_SCALE", "sqrt"),
      choices=("none", "sqrt", "linear"),
      help="escala do LR de pico com o numero de GPUs (lote global)")
    a("--warmup_epochs", type=float, default=5.0)
    a("--min_lr_ratio", type=float, default=0.01, help="LR final = pico * ratio")
    a("--weight_decay", type=float, default=0.05)
    a("--beta1", type=float, default=0.9)
    a("--beta2", type=float, default=0.999)
    a("--eps", type=float, default=1e-8)
    a("--grad_clip", type=float, default=1.0)
    a("--drop_path", type=float, default=0.0)
    a("--head_dropout", type=float, default=0.0)
    a("--layer_decay", type=float, default=1.0, help="<1 liga decaimento por camada (ViT)")
    # reducao de tokens (CvT)
    a("--token_reduction", type=int, default=0)
    a("--tr_keep", type=float, default=0.7, help="fracao mantida em CADA ponto de poda")
    a("--tr_locs", default="2,5,8", help="blocos do estagio 3 antes dos quais poda")
    # augmentation (identica nos dois frameworks, feita na GPU)
    a("--aug_rot_deg", type=float, default=15.0)
    a("--aug_color", type=float, default=0.10)
    # telemetria / registro
    a("--idle_seconds", type=float, default=float(_env("HCPA_IDLE_SECONDS", "10")),
      help="mede potencia ociosa antes do treino (0 desliga)")
    a("--log_lr_steps", type=int, default=int(_env("HCPA_LOG_LR_STEPS", "1")))
    a("--max_steps", type=int, default=0, help="DEBUG: corta a epoca em N passos")
    return p


def lr_scale_factor(mode: str, world: int) -> float:
    mode = (mode or "none").lower()
    if mode == "linear":
        return float(world)
    if mode == "sqrt":
        return math.sqrt(world)
    return 1.0


# ----------------------------------------------------------- geometria -------
def epoch_geometry(n_train: int, batch: int, world: int, lcm: int = LCM_SCALES):
    """(imagens_por_epoca, passos_por_epoca) iguais em todas as escalas que dividem lcm."""
    if lcm % world != 0:
        unit = batch * world
        print(f"[geom][AVISO] world={world} nao divide {lcm}; imagens/epoca deixam de "
              f"ser iguais entre escalas")
    else:
        unit = batch * lcm
    imgs = (n_train // unit) * unit
    if imgs == 0:
        raise SystemExit(f"[geom] treino com {n_train} imagens < 1 unidade de {unit}")
    return imgs, imgs // (batch * world)


class EpochSampler:
    """Amostrador distribuido com semente E epoca.

    Corrige o defeito (a) da bateria antiga: a ordem muda a cada epoca (a epoca
    entra na semente) e entre execucoes (a semente da execucao tambem entra).
    O lote global k e sempre perm[k*B*W:(k+1)*B*W], e o rank r pega a fatia r
    dele -- logo a sequencia de imagens e a mesma em qualquer escala, so o
    tamanho do lote global muda. Implementacao unica para PyTorch e TF.
    """

    def __init__(self, n: int, imgs_per_epoch: int, batch: int, world: int, rank: int, seed: int):
        self.n, self.imgs, self.batch = n, imgs_per_epoch, batch
        self.world, self.rank, self.seed = world, rank, seed
        self.steps = imgs_per_epoch // (batch * world)

    def epoch_indices(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng([int(self.seed), int(epoch)])
        perm = rng.permutation(self.n)[: self.imgs]
        perm = perm.reshape(self.steps, self.world, self.batch)
        return perm[:, self.rank, :].copy()


def eval_shard(n: int, batch: int, world: int, rank: int):
    """Fatia de avaliacao do rank: `per = ceil(n/world)` imagens, em lotes de `batch` com o
    ULTIMO lote menor. Todos os ranks tem o mesmo `per` (o all_gather exige), entao o
    preenchimento total e de no maximo world-1 imagens (repetem o indice 0 e sao
    descartadas depois do all_gather).

    Antes o preenchimento ia ate multiplo de batch*world: +4,7% de imagens em 1 GPU e +40%
    em 8 GPUs no HCPA, inflando a energia de validacao justamente nas escalas maiores.
    Retorna (lista de arrays de indices, per).
    """
    per = int(math.ceil(n / world))
    allidx = np.arange(per * world)
    allidx[allidx >= n] = 0
    mine = allidx[rank * per:(rank + 1) * per]
    return [mine[i:i + batch] for i in range(0, per, batch)], per


# ------------------------------------------------------------- escalonador ---
class WarmupCosine:
    """Warmup linear + cosseno, POR PASSO. Mesma formula nos dois frameworks."""

    def __init__(self, peak: float, total_steps: int, warmup_steps: int, min_ratio: float):
        self.peak = float(peak)
        self.total = int(total_steps)
        self.warm = int(max(0, warmup_steps))
        self.min_lr = float(peak) * float(min_ratio)

    def __call__(self, step: int) -> float:
        if step < self.warm:
            return self.peak * (step + 1) / self.warm
        t = (step - self.warm) / max(1, self.total - self.warm)
        t = min(max(t, 0.0), 1.0)
        return self.min_lr + (self.peak - self.min_lr) * 0.5 * (1.0 + math.cos(math.pi * t))


# --------------------------------------------------------------- metricas ----
def roc_auc(y, s) -> float:
    """AUC exata. Escores nao finitos -> NaN (registrado), em vez de derrubar o treino."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    if y.min() == y.max() or not np.all(np.isfinite(s)):
        if not np.all(np.isfinite(s)):
            print(f"[ATENCAO] {int((~np.isfinite(s)).sum())} escores nao finitos; AUC = NaN", flush=True)
        return float("nan")
    return float(roc_auc_score(y, s))


def threshold_at_sensitivity(y, s, target: float = 0.95):
    """Maior limiar cuja sensibilidade >= target. Retorna (limiar, sens, spec)."""
    from sklearn.metrics import roc_curve
    if not np.all(np.isfinite(np.asarray(s, dtype=np.float64))):
        return float("nan"), float("nan"), float("nan")
    # drop_intermediate=False: com o default, pontos colineares de trechos verticais da ROC
    # sao descartados e o "maior limiar com sens >= alvo" saia mais baixo que o exato.
    fpr, tpr, thr = roc_curve(np.asarray(y), np.asarray(s), drop_intermediate=False)
    ok = np.where(tpr >= target)[0]
    if len(ok) == 0:
        return float("nan"), float("nan"), float("nan")
    i = ok[0]
    t = thr[i]
    if not np.isfinite(t):          # roc_curve comeca em +inf
        t = 1.0
    return float(t), float(tpr[i]), float(1.0 - fpr[i])


def binary_metrics(y, s, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(np.int64)
    p = (np.asarray(s) >= thr).astype(np.int64)
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if (tp and (prec + sens)) else 0.0
    return dict(sens=sens, spec=spec, precision=prec, f1=f1, tp=tp, tn=tn, fp=fp, fn=fn)


def bce_loss_np(y, s) -> float:
    s = np.asarray(s, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        return float("nan")
    s = np.clip(s, 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=np.float64)
    return float(-(y * np.log(s) + (1 - y) * np.log(1 - s)).mean())


# ------------------------------------------------------------- resultados ----
CSV_FIELDS = [
    # esquema antigo (as analises existentes leem estas colunas por nome)
    "epoch", "stage", "train_loss", "train_throughput_img_s", "train_elapsed_s",
    "train_gpu_mem_peak_mb", "train_energy_j", "train_avg_power_w", "train_gpu_util_pct",
    "train_mem_util_pct", "train_busy_time_s",
    "val_loss", "val_auc", "val_precision", "val_f1", "val_sens", "val_spec",
    "val_spec_at_sens95", "val_elapsed_s", "val_gpu_mem_peak_mb", "val_energy_j",
    "val_avg_power_w",
    "test_auc", "test_precision", "test_f1", "test_sens", "test_spec",
    "test_spec_at_sens95", "test_throughput_img_s", "test_elapsed_s",
    "test_gpu_mem_peak_mb", "test_energy_j", "test_avg_power_w",
    "lr", "total_train_time_s",
    # v2
    "lr_start", "train_steps", "train_images", "train_nonfinite_steps",
    "train_grad_norm_mean", "train_grad_norm_max",
    "val_thr_sens95", "val_sens_at_thr",
    "test_thr_from_val", "test_sens_at_valthr", "test_spec_at_valthr",
    "best_epoch", "energy_gpus_counted", "run_energy_j", "run_elapsed_s",
    "idle_power_w",
]


class CsvLog:
    def __init__(self, path: Path, enabled: bool):
        self.path = Path(path)
        self.enabled = enabled
        if enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=CSV_FIELDS).writeheader()

    def row(self, d: dict):
        if not self.enabled:
            return
        out = {k: ("" if d.get(k) is None else d.get(k)) for k in CSV_FIELDS}
        with open(self.path, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=CSV_FIELDS).writerow(out)


class LrLog:
    """Grava o LR efetivamente aplicado a cada passo (teste da correcao (c))."""

    def __init__(self, path: Path, enabled: bool):
        self.enabled = enabled
        self.buf = []
        self.path = Path(path)
        if enabled:
            with open(self.path, "w") as fh:
                fh.write("global_step,epoch,lr\n")

    def add(self, step, epoch, lr):
        if self.enabled:
            self.buf.append(f"{step},{epoch},{lr:.10g}\n")

    def flush(self):
        if self.enabled and self.buf:
            with open(self.path, "a") as fh:
                fh.writelines(self.buf)
            self.buf = []


def save_scores(path: Path, names, labels, scores):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "image_name", "label", "score"])
        for i, (n, y, s) in enumerate(zip(names, labels, scores)):
            w.writerow([i, n, int(y), f"{float(s):.8g}"])


def save_roc(path: Path, y, s):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(np.asarray(y), np.asarray(s), drop_intermediate=False)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["thresholds", "tpr", "fpr", "sens", "spec"])
        for a, b, c in zip(thr, tpr, fpr):
            w.writerow([a, b, c, b, 1 - c])


def node_meta(node_rank: int, extra: dict | None = None) -> dict:
    """Hostname e UUID/power cap das GPUs locais -- registra o no fisico."""
    meta = {"node_rank": node_rank, "hostname": socket.gethostname(),
            "time_unix": time.time(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import pynvml as nv
        nv.nvmlInit()
        gpus = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            def _s(x):
                return x.decode() if isinstance(x, bytes) else x
            g = {"index": i, "name": _s(nv.nvmlDeviceGetName(h)), "uuid": _s(nv.nvmlDeviceGetUUID(h))}
            try:
                g["power_limit_w"] = nv.nvmlDeviceGetPowerManagementLimit(h) / 1000.0
            except Exception:
                pass
            try:
                g["pci_bus_id"] = _s(nv.nvmlDeviceGetPciInfo(h).busId)
            except Exception:
                pass
            gpus.append(g)
        meta["gpus"] = gpus
        meta["driver"] = nv.nvmlSystemGetDriverVersion()
        if isinstance(meta["driver"], bytes):
            meta["driver"] = meta["driver"].decode()
    except Exception as exc:
        meta["nvml_error"] = repr(exc)
    if extra:
        meta.update(extra)
    return meta


def _parse_cpulist(txt: str):
    out = set()
    for part in txt.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def pin_to_gpu_numa(local_rank: int):
    """Prende o processo aos nucleos do no NUMA da SUA GPU (idem nos dois frameworks).

    No GH200 cada GPU tem o seu Grace (72 nucleos + LPDDR); sem isso o
    escalonador do SO espalha as threads e a memoria pinned pelos 4 Graces.
    Usa so nucleos que a alocacao do SLURM permite; se a intersecao for vazia,
    nao mexe. Retorna (no_numa, n_cpus) ou None.
    """
    if os.environ.get("HCPA_NUMA_PIN", "1") != "1":
        return None
    try:
        import gpu_energy as ge
        hs = ge._resolve_all_local_handles()
        if not hs:
            return None
        bus = ge._nvml.nvmlDeviceGetPciInfo(hs[local_rank % len(hs)]).busId
        bus = (bus.decode() if isinstance(bus, bytes) else bus).lower()[-12:]
        node = int(open(f"/sys/bus/pci/devices/{bus}/numa_node").read().strip())
        if node < 0:
            return None
        cpus = _parse_cpulist(open(f"/sys/devices/system/node/node{node}/cpulist").read())
        tgt = cpus & os.sched_getaffinity(0)
        if not tgt:
            return None
        # sched_setaffinity(0) so afeta a thread chamadora: aplica a TODAS as
        # threads ja vivas (CUDA/TF criam pools antes); as novas herdam.
        for tid in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(tid), tgt)
            except OSError:
                pass
        return node, len(tgt)
    except Exception:
        return None


def write_json(path: Path, obj: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    os.replace(tmp, path)


def epoch_summary(epoch, total, tr_loss, thr, val_auc, lr, nonfinite, elapsed):
    return (f"[E{epoch:03d}/{total}] loss={tr_loss:.4f} valAUC={val_auc:.4f} "
            f"thr={thr:.0f} img/s lr={lr:.3e} nonfinite={nonfinite} t={elapsed:.1f}s")
