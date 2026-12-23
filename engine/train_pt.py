"""Motor de treino PyTorch da bateria v2.

Uma abordagem = uma configuracao deste motor (ver v2/approaches/*.env):
  pytorch_base / pytorch_opt  -> InceptionV3 (fp32 | bf16 + torch.compile + channels_last)
  hybrid / hybrid_opt         -> CvT-13 (fp32 | bf16 + compile + reducao de tokens)
  retfound_green              -> ViT-S/14 RETFound-Green (bf16, layer decay, drop path)

Correcoes em relacao a bateria antiga (numeracao do relatorio de revisao):
  (a) amostrador com semente da execucao + epoca (common.EpochSampler)
  (b) seletor de tokens treinavel (cvt.py)
  (c) LR por passo de uma funcao unica (common.WarmupCosine), gravado em lr_steps.csv
  (4) lotes nao finitos: detectados e pulados NA GPU (AdamW fundido com found_inf),
      contados sem sincronizar a cada passo; lidos 1x por epoca
  (5) escala do LR = argumento explicito + gravada no CSV/meta
  (7) cache persistente do Inductor/Triton (TORCHINDUCTOR_CACHE_DIR no disco
      compartilhado) + aquecimento fora das janelas medidas, igual para todas
  - TF32 e cudnn.benchmark ligados em TODAS as abordagens
  - find_unused_parameters=False
  - mesmo numero de imagens por epoca em todas as escalas
  - escores por imagem salvos; limiar de 95% de sensibilidade fixado na VALIDACAO
  - energia somada entre nos pelo proprio coletivo (sem sidecar/merge)
"""
from __future__ import annotations

import math
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CsvLog, EpochSampler, LrLog, WarmupCosine, binary_metrics, bce_loss_np,  # noqa: E402
                    build_parser, epoch_geometry, epoch_summary, eval_shard, lr_scale_factor,
                    node_meta, pin_to_gpu_numa, roc_auc, save_roc, save_scores,
                    threshold_at_sensitivity, write_json)
from data_cache import BatchProducer, load_split, prepare_all  # noqa: E402
from gpu_energy import EnergyScope, GpuTelemetry  # noqa: E402
from models_pt import NORM, build_model, param_groups  # noqa: E402


# ------------------------------------------------------------ distribuicao --
class Dist:
    def __init__(self):
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(self.world)))
        self.node_rank = self.rank // max(1, self.local_world)
        torch.cuda.set_device(self.local_rank)
        self.dev = torch.device("cuda", self.local_rank)
        if self.world > 1:
            dist.init_process_group("nccl", timeout=timedelta(hours=1))
        self.main = self.rank == 0
        self.meter = self.local_rank == 0       # mede a energia de TODAS as GPUs do no

    def barrier(self):
        torch.cuda.synchronize(self.dev)
        if self.world > 1:
            dist.barrier(device_ids=[self.local_rank])
            torch.cuda.synchronize(self.dev)

    def allreduce(self, vals, op="sum"):
        t = torch.tensor(vals, dtype=torch.float64, device=self.dev)
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.SUM if op == "sum" else dist.ReduceOp.MAX)
        return t.tolist()

    def gather_scores(self, local: torch.Tensor) -> np.ndarray:
        if self.world == 1:
            return local.float().cpu().numpy()
        out = torch.empty(local.numel() * self.world, dtype=local.dtype, device=local.device)
        dist.all_gather_into_tensor(out, local.contiguous())
        return out.float().cpu().numpy()


class Window:
    """Janela medida: sync + barreira em TODOS os ranks nas duas bordas; o rank
    local 0 de cada no le o contador NVML das GPUs do no; a soma entre nos sai
    de um all_reduce feito DEPOIS de fechar a janela."""

    def __init__(self, d: Dist, tele):
        self.d, self.tele = d, tele

    def begin(self):
        self.d.barrier()
        self.t0 = time.perf_counter()
        self.scope = EnergyScope(self.tele, sync=False).start() if self.d.meter else None
        return self

    def end(self) -> dict:
        self.d.barrier()
        el = time.perf_counter() - self.t0
        s = self.scope
        if s is not None:
            s.stop()
        e = (s.energy_j or 0.0) if s else 0.0
        n = (s.tele.n_gpus if s.energy_j is not None else 0) if s else 0
        pw = (s.avg_power_w or 0.0) if s else 0.0
        ut = ((s.avg_util_pct or 0.0) * n) if s else 0.0
        mu = ((s.avg_mem_util_pct or 0.0) * n) if s else 0.0
        e, n, pw, ut, mu = self.d.allreduce([e, n, pw, ut, mu], "sum")
        (pk,) = self.d.allreduce([(s.peak_mem_mb or 0.0) if s else 0.0], "max")
        return dict(elapsed=el, energy=e, gpus=int(n), power=pw,
                    util=(ut / n if n else None), mem_util=(mu / n if n else None), peak_mem=pk)


# ---------------------------------------------------------------- aumento ----
class GpuAugment:
    """Aumento por amostra na GPU. Definicao identica a do motor TF:
    flip H (p=.5), flip V (p=.5), rotacao U(-r, r) com preenchimento preto,
    brilho e contraste U(1-c, 1+c). Depois normaliza com a media/desvio do modelo."""

    def __init__(self, model_name, rot_deg, color, seed, dev, channels_last):
        mean, std = NORM[model_name]
        self.mean = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=dev).view(1, 3, 1, 1)
        self.rot = math.radians(rot_deg)
        self.color = color
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(seed))
        self.cl = channels_last

    def __call__(self, x_u8, train: bool):
        # .contiguous(): o permute de um lote NHWC mantem strides channels_last, e sem
        # isto a AVALIACAO das abordagens "base" rodava em NHWC (o treino nao, porque o
        # grid_sample devolve NCHW). Agora o formato e o mesmo no treino e na avaliacao,
        # e channels_last so entra quando a receita pede.
        x = x_u8.permute(0, 3, 1, 2).float().contiguous()
        if train:
            b = x.shape[0]
            r = torch.rand(b, 5, device=x.device, generator=self.gen)
            x = torch.where((r[:, 0] < 0.5).view(b, 1, 1, 1), x.flip(3), x)
            x = torch.where((r[:, 1] < 0.5).view(b, 1, 1, 1), x.flip(2), x)
            ang = (r[:, 2] * 2 - 1) * self.rot
            c, s, z = ang.cos(), ang.sin(), torch.zeros_like(ang)
            theta = torch.stack((torch.stack((c, -s, z), 1), torch.stack((s, c, z), 1)), 1)
            grid = F.affine_grid(theta, list(x.shape), align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            bri = (1 + (r[:, 3] * 2 - 1) * self.color).view(b, 1, 1, 1)
            con = (1 + (r[:, 4] * 2 - 1) * self.color).view(b, 1, 1, 1)
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (((x - m) * con + m) * bri).clamp_(0.0, 255.0)
        x = (x / 255.0 - self.mean) / self.std
        if self.cl:
            x = x.contiguous(memory_format=torch.channels_last)
        return x


class PinnedSlots:
    def __init__(self, n, batch, size):
        self.x = [torch.empty((batch, size, size, 3), dtype=torch.uint8, pin_memory=True) for _ in range(n)]
        self.y = [torch.empty((batch,), dtype=torch.float32, pin_memory=True) for _ in range(n)]
        self.ev = [None] * n

    def reset(self):
        for ev in self.ev:
            if ev is not None:
                ev.synchronize()
        self.ev = [None] * len(self.ev)

    def alloc(self, i, b):
        return self.x[i][:b].numpy(), self.y[i][:b].numpy()

    def wait(self, i):
        ev = self.ev[i]
        if ev is not None:
            ev.synchronize()

    def to_device(self, i, b, dev):
        x = self.x[i][:b].to(dev, non_blocking=True)
        y = self.y[i][:b].to(dev, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.ev[i] = ev
        return x, y


def log(d: Dist, *a):
    if d.main:
        print(*a, flush=True)


# ------------------------------------------------------------------- main ----
def main():
    args = build_parser("pytorch").parse_args()
    t_proc0 = time.time()
    d = Dist()
    res = Path(args.results_dir)
    if d.main:
        res.mkdir(parents=True, exist_ok=True)
    tele = GpuTelemetry() if d.meter else None
    run_scope = EnergyScope(tele, sync=False).start() if d.meter else None

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    random.seed(args.seed + d.rank)
    np.random.seed(args.seed + d.rank)
    torch.manual_seed(args.seed)               # init da cabeca igual em todos os ranks
    bf16 = args.precision == "bf16"

    if d.meter:
        write_json(Path(args.results_dir) / f"node_meta_node{d.node_rank}.json",
                   node_meta(d.node_rank, {"framework": "pytorch", "torch": torch.__version__,
                                           "cuda": torch.version.cuda, "local_world": d.local_world,
                                           "gpus_medidas_uuid": tele.uuids() if tele else None}))

    # ---- dados (decodificacao fora de qualquer janela medida)
    t0 = time.time()
    decode_s = prepare_all(args.data_dir, args.dataset, args.img_size, args.cache_dir, d.local_rank,
                           log=lambda *a: print(*a, flush=True))
    d.barrier()
    numa = pin_to_gpu_numa(d.local_rank)      # depois da decodificacao (que usa o no todo)
    log(d, f"[numa] rank local 0 preso ao no NUMA {numa[0]} ({numa[1]} cpus)" if numa else "[numa] sem pinning")
    tr_x, tr_y, _ = load_split(args.dataset, "train", args.img_size, args.cache_dir)
    va_x, va_y, va_names = load_split(args.dataset, "val", args.img_size, args.cache_dir)
    te_x, te_y, te_names = load_split(args.dataset, "test", args.img_size, args.cache_dir)
    data_s = time.time() - t0
    B = args.batch_size
    imgs_epoch, steps = epoch_geometry(len(tr_y), B, d.world)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    sampler = EpochSampler(len(tr_y), imgs_epoch, B, d.world, d.rank, args.seed)
    total_steps = steps * args.epochs
    warm = int(round(args.warmup_epochs * steps))
    factor = lr_scale_factor(args.lr_scale, d.world)
    peak = args.base_lr * factor
    sched = WarmupCosine(peak, total_steps, warm, args.min_lr_ratio)
    log(d, f"[geom] treino={len(tr_y)} val={len(va_y)} teste={len(te_y)} | world={d.world} "
           f"lote_global={B * d.world} img/epoca={imgs_epoch} passos/epoca={steps}")
    log(d, f"[lr] base={args.base_lr:.3e} escala={args.lr_scale} (x{factor:.3f}) pico={peak:.3e} "
           f"warmup={warm} passos total={total_steps} min={peak * args.min_lr_ratio:.3e}")

    # ---- modelo / otimizador
    t0 = time.time()
    model = build_model(args).to(d.dev)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    groups = param_groups(model, args.weight_decay, args.layer_decay)
    params = [p for g in groups for p in g["params"]]
    # AdamW FUNDIDO em todas as abordagens: aceita `found_inf` (pula o passo na
    # propria GPU, sem sincronizar) e `grad_scale` (aplica o recorte de gradiente
    # dentro do kernel). Mesma semantica do clip_grad_norm_ + step.
    opt = torch.optim.AdamW(groups, lr=peak, betas=(args.beta1, args.beta2), eps=args.eps,
                            weight_decay=args.weight_decay, fused=True)
    train_model = model
    if d.world > 1:
        train_model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[d.local_rank], find_unused_parameters=False,
            gradient_as_bucket_view=True)
    eval_model = model
    if args.compile:
        train_model = torch.compile(train_model)
        eval_model = torch.compile(model)
    n_params = sum(p.numel() for p in model.parameters())
    log(d, f"[modelo] {args.model} params={n_params / 1e6:.2f}M precisao={args.precision} "
           f"compile={args.compile} channels_last={args.channels_last} grupos={len(groups)}")
    if args.model == "cvt13" and args.token_reduction:
        g = (args.img_size + 4 - 7) // 4 + 1
        g = (g + 2 - 3) // 2 + 1
        g = (g + 2 - 3) // 2 + 1
        log(d, f"[tr] grade estagio 3 = {g}x{g}; tokens ativos por bloco: {model.keep_schedule(g * g)}")
    aug = GpuAugment(args.model, args.aug_rot_deg, args.aug_color, args.seed * 1000 + d.rank, d.dev,
                     bool(args.channels_last))
    # dropout/drop path/Gumbel independentes por rank (o init ja foi igual em todos)
    torch.manual_seed(args.seed * 7919 + d.rank)
    build_s = time.time() - t0

    eval_slots = PinnedSlots(6, B, args.img_size)
    eval_zeros = np.zeros(max(len(va_y), len(te_y)), np.float32)
    nonfinite = torch.zeros((), dtype=torch.int64, device=d.dev)
    loss_sum = torch.zeros((), dtype=torch.float64, device=d.dev)
    gn_sum = torch.zeros((), dtype=torch.float64, device=d.dev)   # norma global ANTES do recorte
    gn_max = torch.zeros((), dtype=torch.float64, device=d.dev)

    def sync_buffers():
        """Estatisticas de BN = MEDIA entre as replicas (float); demais buffers do rank 0.
        Mesma semantica do motor TF (read_value de variavel ON_READ com agregacao MEAN)."""
        if d.world > 1:
            for b in model.buffers():
                if b.is_floating_point():
                    dist.all_reduce(b, op=dist.ReduceOp.SUM)
                    b.div_(d.world)
                else:
                    dist.broadcast(b, 0)

    def set_lr(lr):
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_scale"]

    def train_step(xu8, y):
        x = aug(xu8, train=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits = train_model(x)
        loss = F.binary_cross_entropy_with_logits(logits.float().squeeze(1), y)
        loss.backward()
        grads = [p.grad for p in params if p.grad is not None]
        # norma global DEPOIS do all_reduce do DDP -> igual em todos os ranks
        total = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        bad = ~torch.isfinite(total)
        opt.found_inf = bad.float()
        opt.grad_scale = torch.clamp(total / args.grad_clip, min=1.0) if args.grad_clip > 0 else None
        opt.step()
        opt.zero_grad(set_to_none=True)
        gn_sum.add_(torch.where(bad, torch.zeros_like(total), total).double())
        torch.maximum(gn_max, torch.where(bad, torch.zeros_like(total), total).double(), out=gn_max)
        return loss.detach(), bad

    @torch.no_grad()
    def predict(images, idx_batches) -> torch.Tensor:
        eval_model.eval()
        total = sum(len(b) for b in idx_batches)
        out = torch.empty(total, dtype=torch.float32, device=d.dev)
        slots = eval_slots                     # alocados uma vez, fora das janelas medidas
        slots.reset()
        prod = BatchProducer(images, eval_zeros[: len(images)], idx_batches, depth=4,
                             alloc=slots.alloc, wait_slot=slots.wait)
        o = 0
        for slot, xb, _ in prod:              # o ultimo lote pode ser menor (eval_shard)
            n = len(xb)
            xu8, _y = slots.to_device(slot, n, d.dev)
            x = aug(xu8, train=False)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                lg = eval_model(x)
            out[o:o + n] = torch.sigmoid(lg.float().reshape(-1))
            o += n
        return out

    # ---- aquecimento (compilacao/autotune) FORA das janelas, igual p/ todas
    t0 = time.time()
    snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()
    wb = sampler.epoch_indices(10 ** 6)[:2]
    set_lr(0.0)
    for idx in wb:
        xb = torch.from_numpy(np.take(tr_x, idx, axis=0)).to(d.dev)
        yb = torch.from_numpy(tr_y[idx].astype(np.float32)).to(d.dev)
        train_step(xb, yb)
    model.load_state_dict(snap)
    opt.state.clear()
    gn_sum.zero_(); gn_max.zero_()
    del snap
    va_idx, va_per = eval_shard(len(va_y), B, d.world, d.rank)
    te_idx, te_per = eval_shard(len(te_y), B, d.world, d.rank)
    # compila/autotune os formatos de avaliacao: lote cheio e os ultimos lotes (menores)
    # da validacao e do teste -- senao a 1a validacao/teste pagaria isso dentro da janela
    predict(va_x, [va_idx[0], va_idx[-1]])
    predict(te_x, [te_idx[-1]])
    d.barrier()
    warmup_s = time.time() - t0
    log(d, f"[aquecimento] {warmup_s:.1f}s (compile/autotune fora das janelas medidas)")

    # ---- potencia ociosa (fronteira de energia)
    idle_w = None
    if args.idle_seconds > 0:
        d.barrier()
        sc = EnergyScope(tele, sync=False).start() if d.meter else None
        time.sleep(args.idle_seconds)
        if sc:
            sc.stop()
        e, el = d.allreduce([(sc.energy_j or 0.0) if sc else 0.0, sc.elapsed_s if (sc and d.main) else 0.0])
        idle_w = e / el if el else None
        log(d, f"[ocioso] {idle_w:.1f} W somando as GPUs do job" if idle_w else "[ocioso] sem leitura")

    # ---- treino
    csvlog = CsvLog(res / f"{args.model}-{args.run_id}.csv", d.main)
    lrlog = LrLog(res / "lr_steps.csv", d.main and args.log_lr_steps)
    val_scores_all = np.zeros((args.epochs, len(va_y)), dtype=np.float32) if d.main else None
    best = dict(auc=-1.0, epoch=-1, state=None, thr=float("nan"))
    win = Window(d, tele)
    gstep = 0
    nonfinite_total = 0
    nan_streak = 0
    t_train0 = None
    slots = PinnedSlots(6, B, args.img_size)

    def all_batches():
        for ep in range(args.epochs):
            for idx in sampler.epoch_indices(ep)[:steps]:
                yield idx

    prod = iter(BatchProducer(tr_x, tr_y, all_batches(), depth=4, alloc=slots.alloc, wait_slot=slots.wait))
    for ep in range(args.epochs):
        model.train()
        loss_sum.zero_(); nonfinite.zero_(); gn_sum.zero_(); gn_max.zero_()
        lr_start = sched(gstep)
        w = win.begin()
        if t_train0 is None:
            t_train0 = w.t0
        for _ in range(steps):
            slot, xb, yb = next(prod)
            xu8, y = slots.to_device(slot, len(xb), d.dev)
            lr = sched(gstep)
            set_lr(lr)
            loss, bad = train_step(xu8, y)
            loss_sum.add_(torch.where(bad, torch.zeros_like(loss), loss).double())
            nonfinite.add_(bad.long())
            lrlog.add(gstep, ep, lr)
            gstep += 1
        tw = w.end()
        # `bad` vem da norma global (depois do all_reduce), igual em todos os ranks: o numero
        # de PASSOS nao finitos e o do proprio rank (somar entre ranks multiplicava por world).
        nf = int(nonfinite.item())
        (ls,) = d.allreduce([float(loss_sum.item())])
        gnm = gn_sum.item() / max(1, steps - nf)
        gnx = gn_max.item()
        nonfinite_total += nf
        tr_loss = ls / max(1, (steps - nf) * d.world)
        if nf == steps:
            raise SystemExit(f"[ABORTA] todos os {steps} passos da epoca {ep} foram nao finitos")
        if nf > 0:   # o passo foi pulado, mas o forward ja atualizou as running stats do BN
            ruins = [n for n, b in model.named_buffers() if b.is_floating_point() and not torch.isfinite(b).all()]
            if ruins:
                raise SystemExit(f"[ABORTA] buffers nao finitos apos lote nao finito: {ruins[:5]}")

        # validacao (janela propria; reuniao das predicoes e metricas FORA dela).
        # Antes: buffers de BN do rank 0 em todos (o ultimo passo de cada rank atualiza
        # as running stats com o proprio lote; sem isto cada fatia da validacao era
        # avaliada com estatisticas diferentes e o melhor estado diferia entre ranks).
        sync_buffers()
        w = win.begin()
        local = predict(va_x, va_idx)
        vw = w.end()
        s_all = d.gather_scores(local)[:len(va_y)]
        auc = roc_auc(va_y, s_all)
        thr95, sens_thr, spec95 = threshold_at_sensitivity(va_y, s_all, 0.95)
        m = binary_metrics(va_y, s_all, 0.5)
        if d.main:
            val_scores_all[ep] = s_all
        nan_streak = nan_streak + 1 if not np.isfinite(auc) else 0
        if nan_streak >= 3:
            raise SystemExit(f"[ABORTA] AUC de validacao NaN por {nan_streak} epocas seguidas (modelo divergiu)")
        if auc > best["auc"]:
            best.update(auc=auc, epoch=ep, thr=thr95,
                        state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
        csvlog.row(dict(
            epoch=ep, stage="finetune", train_loss=tr_loss,
            train_throughput_img_s=steps * B * d.world / tw["elapsed"], train_elapsed_s=tw["elapsed"],
            train_gpu_mem_peak_mb=tw["peak_mem"], train_energy_j=tw["energy"], train_avg_power_w=tw["power"],
            train_gpu_util_pct=tw["util"], train_mem_util_pct=tw["mem_util"],
            train_busy_time_s=(tw["elapsed"] * tw["util"] / 100.0) if tw["util"] is not None else None,
            val_loss=bce_loss_np(va_y, s_all), val_auc=auc, val_precision=m["precision"], val_f1=m["f1"],
            val_sens=m["sens"], val_spec=m["spec"], val_spec_at_sens95=spec95, val_thr_sens95=thr95,
            val_sens_at_thr=sens_thr, val_elapsed_s=vw["elapsed"], val_gpu_mem_peak_mb=vw["peak_mem"],
            val_energy_j=vw["energy"], val_avg_power_w=vw["power"],
            lr=lr, lr_start=lr_start, train_steps=steps, train_images=steps * B * d.world,
            train_nonfinite_steps=nf, train_grad_norm_mean=gnm, train_grad_norm_max=gnx,
            energy_gpus_counted=tw["gpus"], best_epoch=best["epoch"]))
        lrlog.flush()
        log(d, epoch_summary(ep, args.epochs, tr_loss, steps * B * d.world / tw["elapsed"], auc, lr, nf,
                             tw["elapsed"]))
        if d.main and (ep % 10 == 9 or ep == args.epochs - 1):
            np.save(res / "val_scores_by_epoch.npy", val_scores_all[:ep + 1])
    total_train_s = time.perf_counter() - t_train0

    # ---- teste com o melhor estado (por AUC de validacao)
    model.load_state_dict(best["state"])
    w = win.begin()
    local = predict(te_x, te_idx)
    tw = w.end()
    s_te = d.gather_scores(local)[:len(te_y)]
    te_auc = roc_auc(te_y, s_te)
    m = binary_metrics(te_y, s_te, 0.5)
    _, _, te_spec95_oracle = threshold_at_sensitivity(te_y, s_te, 0.95)
    mv = binary_metrics(te_y, s_te, best["thr"]) if np.isfinite(best["thr"]) else {}
    if d.main:
        np.save(res / "val_labels.npy", va_y)
        save_scores(res / "scores_test.csv", te_names, te_y, s_te)
        save_scores(res / "scores_val_best.csv", va_names, va_y, val_scores_all[best["epoch"]])
        save_roc(res / f"{args.dataset}-{args.run_id}-thresholds.csv", te_y, s_te)
        _wout = os.environ.get("HCPA_WEIGHTS_OUT", "").strip()
        if _wout:
            torch.save({"state_dict": best["state"], "epoch": best["epoch"]}, _wout)

    # ---- energia da execucao inteira (inclui decodificacao, aquecimento, teste)
    if run_scope is not None:
        run_scope.stop()
    run_e, run_n = d.allreduce([(run_scope.energy_j or 0.0) if run_scope else 0.0,
                                (run_scope.tele.n_gpus if run_scope else 0)])
    run_el = time.time() - t_proc0
    if d.main:
        write_json(res / "run_meta.json", dict(
            approach=args.approach, framework="pytorch", args=vars(args), world=d.world,
            local_world=d.local_world, nodes=d.world // max(1, d.local_world), global_batch=B * d.world,
            images_per_epoch=imgs_epoch, steps_per_epoch=steps, total_steps=total_steps,
            warmup_steps=warm, lr_scale_factor=factor, peak_lr=peak, min_lr=peak * args.min_lr_ratio,
            params_m=n_params / 1e6, decode_s=decode_s, data_load_s=data_s, build_s=build_s,
            warmup_s=warmup_s, idle_power_w=idle_w, total_train_time_s=total_train_s, numa_pin=numa,
            run_elapsed_s=run_el, run_energy_j=run_e, nonfinite_steps_total=nonfinite_total,
            best_epoch=best["epoch"], best_val_auc=best["auc"], val_thr_sens95=best["thr"],
            test_auc=te_auc, test_sens_at_valthr=mv.get("sens"), test_spec_at_valthr=mv.get("spec"),
            torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()))
    # a linha final_test define 'execucao completa' para o job e o alimentador:
    # so e gravada depois do run_meta.json
    csvlog.row(dict(
        epoch=args.epochs, stage="final_test", test_auc=te_auc, test_precision=m["precision"],
        test_f1=m["f1"], test_sens=m["sens"], test_spec=m["spec"], test_spec_at_sens95=te_spec95_oracle,
        test_thr_from_val=best["thr"], test_sens_at_valthr=mv.get("sens"), test_spec_at_valthr=mv.get("spec"),
        test_throughput_img_s=len(te_y) / tw["elapsed"], test_elapsed_s=tw["elapsed"],
        test_gpu_mem_peak_mb=tw["peak_mem"], test_energy_j=tw["energy"], test_avg_power_w=tw["power"],
        lr=sched(gstep - 1), total_train_time_s=total_train_s, best_epoch=best["epoch"],
        energy_gpus_counted=int(run_n), run_energy_j=run_e, run_elapsed_s=run_el, idle_power_w=idle_w))
    if d.main:
        print(f"[final] testAUC={te_auc:.4f} melhor_epoca={best['epoch']} valAUC={best['auc']:.4f} "
              f"sens/spec@limiar_val={mv.get('sens', float('nan')):.3f}/{mv.get('spec', float('nan')):.3f} "
              f"treino={total_train_s:.0f}s energia_exec={run_e / 3.6e6:.4f} kWh", flush=True)
    if d.world > 1:
        d.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
