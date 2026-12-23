"""Motor de treino TensorFlow da bateria v2 (tensorflow_base / tensorflow_opt).

Mesma receita do motor PyTorch (common.py): EfficientNetV2-S com os mesmos pesos
de origem, mesmo amostrador, mesmo LR por passo, mesmo recorte de gradiente,
mesmo aumento na GPU, mesma AUC exata, mesmos escores e limiar na validacao.

Diferencas estruturais em relacao a bateria antiga:
  * UM PROCESSO POR GPU em todas as escalas (tf_launch.py), sempre com
    MultiWorkerMirroredStrategy + NCCL. Antes: 1 processo por no, Mirrored ate
    4 GPUs e MWMS so a partir de 6 -- a passagem 4->6 mudava estrategia, numero
    de hosts e fronteira de no ao mesmo tempo.
  * bordas das janelas: sync do device local + BARREIRA COLETIVA (all-reduce de
    um escalar lido de uma variavel do modelo). Antes a sincronizacao explicita
    falhava no MWMS e as janelas de 6/8 GPUs ficavam invalidas.
  * energia: cada no mede as suas GPUs e a soma sai de um all-reduce do proprio
    MWMS, depois de fechada a janela.
  * semente em tudo (a base antiga nao tinha semente).
  * laco de treino proprio (sem model.fit): janela, passo e metricas sob controle.
precision=bf16 -> politica mixed_bfloat16 (pesos FP32); compile=1 -> XLA no
forward/backward e na avaliacao. O otimizador usa o default do tf_keras
(atualizacao compilada) nas DUAS receitas, como o AdamW fundido nas duas
receitas do PyTorch.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CsvLog, EpochSampler, LrLog, WarmupCosine, binary_metrics, bce_loss_np,  # noqa: E402
                    build_parser, epoch_geometry, epoch_summary, eval_shard, lr_scale_factor,
                    node_meta, pin_to_gpu_numa, roc_auc, save_roc, save_scores,
                    threshold_at_sensitivity, write_json)
from data_cache import BatchProducer, load_split, prepare_all  # noqa: E402
from gpu_energy import EnergyScope, GpuTelemetry  # noqa: E402

# as duas CNNs esperam entrada em [-1, 1] (x/127.5 - 1)
NORM = {"effnetv2s": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "inceptionv3": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}


def main():
    args = build_parser("tensorflow").parse_args()
    t_proc0 = time.time()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)))
    node_rank = rank // max(1, local_world)
    meter = local_rank == 0
    main_rank = rank == 0
    res = Path(args.results_dir)
    if main_rank:
        res.mkdir(parents=True, exist_ok=True)

    tele = GpuTelemetry() if meter else None
    run_scope = EnergyScope(tele, sync=False).start() if meter else None

    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise SystemExit("[tf] nenhuma GPU visivel")
    mygpu = gpus[local_rank % len(gpus)]
    tf.config.set_visible_devices(mygpu, "GPU")
    tf.config.experimental.set_memory_growth(mygpu, True)
    keras = tf.keras                          # tf_keras (Keras 2) no NGC 25.02
    try:
        import tf_keras as _tfk
        keras_version = _tfk.__version__
    except Exception:
        keras_version = getattr(keras, "__version__", "?")
    bf16 = args.precision == "bf16"
    if bf16:
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
    jit = bool(args.compile)
    comm = tf.distribute.experimental.CommunicationOptions(
        implementation=tf.distribute.experimental.CommunicationImplementation.NCCL)
    strategy = tf.distribute.MultiWorkerMirroredStrategy(communication_options=comm)
    if strategy.num_replicas_in_sync != world:
        raise SystemExit(f"[tf] replicas={strategy.num_replicas_in_sync} != WORLD_SIZE={world}")
    # keras.utils.set_random_seed quebra a criacao de camadas no tf_keras 2.17 com
    # Python 3.12 (random.randint(1, 1e9) com float). Mesmo efeito, sem o bug:
    import random as _random
    _random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    def log(*a):
        if main_rank:
            print(*a, flush=True)

    if meter:
        write_json(res / f"node_meta_node{node_rank}.json",
                   node_meta(node_rank, {"framework": "tensorflow", "tf": tf.__version__,
                                         "keras": keras_version, "local_world": local_world}))

    # ---- coletivos utilitarios
    def _local(v):
        return strategy.experimental_local_results(v)[0]

    def _rctx():
        return tf.distribute.get_replica_context()

    @tf.function
    def _ar(v):
        def f(t):
            t = tf.identity(t)          # traz o vetor (criado na CPU) para o device da replica
            return _rctx().all_reduce(tf.distribute.ReduceOp.SUM, t)
        return strategy.run(f, args=(v,))

    @tf.function
    def _ag(v):
        return strategy.run(lambda t: _rctx().all_gather(tf.identity(t)[None, :], axis=0), args=(v,))

    def allreduce(vals, op="sum"):
        """Soma (all_reduce) ou maximo (all_gather + max: ReduceOp nao tem MAX)."""
        if world == 1:
            return [float(x) for x in vals]
        v = tf.constant(vals, dtype=tf.float32)
        if op == "max":
            return [float(x) for x in _local(_ag(v)).numpy().max(axis=0).tolist()]
        return [float(x) for x in _local(_ar(v)).numpy().tolist()]

    @tf.function
    def _gather(t):
        return strategy.run(lambda v: _rctx().all_gather(tf.identity(v), axis=0), args=(t,))

    def gather_scores(t):
        return _local(_gather(t)).numpy() if world > 1 else t.numpy()

    sentinel = {}

    def device_sync():
        try:
            with tf.device("/GPU:0"):
                tf.raw_ops.SyncDevice()
        except Exception:
            v = sentinel.get("v")
            if v is not None:
                _local(v).numpy()

    @tf.function
    def _bar():
        def f():
            v = sentinel["v"]
            x = tf.reduce_sum(tf.cast(v, tf.float32)) * 0.0 + 1.0
            return _rctx().all_reduce(tf.distribute.ReduceOp.SUM, x)
        return strategy.run(f)

    def barrier():
        device_sync()
        if world > 1:
            _local(_bar()).numpy()
            device_sync()

    # ---- dados
    t0 = time.time()
    decode_s = prepare_all(args.data_dir, args.dataset, args.img_size, args.cache_dir, local_rank,
                           log=lambda *a: print(*a, flush=True))
    numa = pin_to_gpu_numa(local_rank)        # depois da decodificacao (que usa o no todo)
    log(f"[numa] rank local 0 preso ao no NUMA {numa[0]} ({numa[1]} cpus)" if numa else "[numa] sem pinning")
    tr_x, tr_y, _ = load_split(args.dataset, "train", args.img_size, args.cache_dir)
    va_x, va_y, va_names = load_split(args.dataset, "val", args.img_size, args.cache_dir)
    te_x, te_y, te_names = load_split(args.dataset, "test", args.img_size, args.cache_dir)
    data_s = time.time() - t0
    B, S = args.batch_size, args.img_size
    GB = B * world
    imgs_epoch, steps = epoch_geometry(len(tr_y), B, world)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    sampler = EpochSampler(len(tr_y), imgs_epoch, B, world, rank, args.seed)
    total_steps = steps * args.epochs
    warm = int(round(args.warmup_epochs * steps))
    factor = lr_scale_factor(args.lr_scale, world)
    peak = args.base_lr * factor
    sched = WarmupCosine(peak, total_steps, warm, args.min_lr_ratio)
    log(f"[geom] treino={len(tr_y)} val={len(va_y)} teste={len(te_y)} | world={world} lote_global={GB} "
        f"img/epoca={imgs_epoch} passos/epoca={steps}")
    log(f"[lr] base={args.base_lr:.3e} escala={args.lr_scale} (x{factor:.3f}) pico={peak:.3e} "
        f"warmup={warm} passos total={total_steps} min={peak * args.min_lr_ratio:.3e}")

    # ---- modelo / otimizador
    t0 = time.time()
    if args.model not in NORM:
        raise SystemExit(f"motor TF: modelo {args.model} nao suportado ({sorted(NORM)})")
    with strategy.scope():
        if args.model == "inceptionv3":
            # Mesma origem dos pesos do timm inception_v3.tf_in1k (dif. max ~1e-3,
            # tests/check_inception_weights.py). Normalizacao feita pelo motor.
            base = keras.applications.InceptionV3(include_top=False, weights="imagenet",
                                                  input_shape=(S, S, 3), pooling="avg")
        else:
            base = keras.applications.EfficientNetV2S(include_top=False, weights="imagenet",
                                                      input_shape=(S, S, 3), pooling="avg",
                                                      include_preprocessing=False)
        x = keras.layers.Dropout(args.head_dropout)(base.output)
        out = keras.layers.Dense(1, dtype="float32",
                                 kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02))(x)
        model = keras.Model(base.input, out)
        # MESMA BN NOS DOIS FRAMEWORKS: o Keras usa momentum 0,99 (media movel de ~100
        # passos); o timm/PyTorch usa 0,1 = 0,9 na convencao Keras (~10 passos). Com 12
        # passos/epoca em 8 GPUs a diferenca muda a AUC de validacao, a escolha da melhor
        # epoca e o teste. Iguala aqui (lido no tracing). Sem gamma nos dois (scale=False no
        # Keras; gamma congelado em 1 no PyTorch).
        for lyr in model.layers:
            if isinstance(lyr, keras.layers.BatchNormalization):
                lyr.momentum = 0.9
        opt = keras.optimizers.AdamW(learning_rate=peak, weight_decay=args.weight_decay,
                                     beta_1=args.beta1, beta_2=args.beta2, epsilon=args.eps)
        tvars = model.trainable_variables
        opt.exclude_from_weight_decay(var_list=[v for v in tvars if len(v.shape) <= 1])
        opt.build(tvars)
        sentinel["v"] = tvars[-1]
    n_params = model.count_params()
    log(f"[modelo] {args.model} (Keras) params={n_params / 1e6:.2f}M precisao={args.precision} "
        f"xla={jit} replicas={strategy.num_replicas_in_sync}")
    # dropout/drop-connect independentes por replica (o init ja foi igual em todas)
    tf.random.set_seed(args.seed * 7919 + rank)
    with tf.device("/GPU:0"):
        nf_acc = tf.Variable(0, dtype=tf.int64, trainable=False)
        loss_acc = tf.Variable(0.0, dtype=tf.float64, trainable=False)
        gn_acc = tf.Variable(0.0, dtype=tf.float64, trainable=False)    # norma global ANTES do recorte
        gn_mx = tf.Variable(0.0, dtype=tf.float64, trainable=False)
    mean = tf.constant(NORM[args.model][0], tf.float32)
    std = tf.constant(NORM[args.model][1], tf.float32)
    rot = math.radians(args.aug_rot_deg)
    cx = (S - 1) / 2.0

    def augment(xu8, seed, train: bool):
        x = tf.cast(xu8, tf.float32)
        if train:
            b = tf.shape(x)[0]
            r = tf.random.stateless_uniform([b, 5], seed=seed)
            x = tf.where((r[:, 0] < 0.5)[:, None, None, None], tf.reverse(x, axis=[2]), x)
            x = tf.where((r[:, 1] < 0.5)[:, None, None, None], tf.reverse(x, axis=[1]), x)
            a = (r[:, 2] * 2 - 1) * rot
            c, s = tf.cos(a), tf.sin(a)
            z = tf.zeros_like(a)
            T = tf.stack([c, -s, cx - c * cx + s * cx, s, c, cx - s * cx - c * cx, z, z], axis=1)
            x = tf.raw_ops.ImageProjectiveTransformV3(
                images=x, transforms=T, output_shape=tf.constant([S, S], tf.int32),
                fill_value=tf.constant(0.0), interpolation="BILINEAR", fill_mode="CONSTANT")
            bri = 1 + (r[:, 3] * 2 - 1) * args.aug_color
            con = 1 + (r[:, 4] * 2 - 1) * args.aug_color
            m = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
            x = (x - m) * con[:, None, None, None] + m
            x = tf.clip_by_value(x * bri[:, None, None, None], 0.0, 255.0)
        return (x / 255.0 - mean) / std

    @tf.function(jit_compile=jit)
    def fwd_bwd(x, y):
        with tf.GradientTape() as tape:
            lg = tf.cast(model(x, training=True), tf.float32)[:, 0]
            loss = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=lg)) / GB
        return loss, tape.gradient(loss, tvars)

    def replica_step(xu8, y, seed):
        x = augment(xu8, seed, True)
        loss, grads = fwd_bwd(x, y)
        ctx = _rctx()
        grads = ctx.all_reduce(tf.distribute.ReduceOp.SUM, grads)     # soma = media global
        loss = ctx.all_reduce(tf.distribute.ReduceOp.SUM, loss)
        gnorm = tf.linalg.global_norm(grads)
        bad = tf.logical_not(tf.math.is_finite(gnorm))
        scale = tf.maximum(1.0, gnorm / args.grad_clip) if args.grad_clip > 0 else tf.constant(1.0)
        grads = [g / scale for g in grads]
        return loss, grads, bad, gnorm

    @tf.function
    def train_step(xu8, y, seed, lr):
        loss, grads, bad, gnorm = strategy.run(replica_step, args=(xu8, y, seed))
        bad_l = _local(bad)
        opt.learning_rate.assign(lr)

        def apply():
            opt.apply_gradients(zip(grads, tvars), skip_gradients_aggregation=True)
            return tf.constant(True)

        tf.cond(bad_l, lambda: tf.constant(False), apply)   # lote nao finito: pula o passo
        loss_l = _local(loss)
        nf_acc.assign_add(tf.cast(bad_l, tf.int64))
        loss_acc.assign_add(tf.where(bad_l, tf.constant(0.0, tf.float64), tf.cast(loss_l, tf.float64)))
        gn = tf.where(bad_l, tf.constant(0.0, tf.float64), tf.cast(_local(gnorm), tf.float64))
        gn_acc.assign_add(gn)
        gn_mx.assign(tf.maximum(gn_mx, gn))
        return loss_l

    @tf.function(jit_compile=jit)
    def eval_fwd(x):
        return tf.sigmoid(tf.cast(model(x, training=False), tf.float32))[:, 0]

    @tf.function
    def eval_step(xu8):
        return strategy.run(lambda v: eval_fwd(augment(v, None, False)), args=(xu8,))

    def predict(images, idx_batches):
        # o ultimo lote pode ser menor (eval_shard): um formato a mais, compilado no aquecimento
        outs = []
        for _slot, xb, _yb in BatchProducer(images, eval_zeros[: len(images)], idx_batches, depth=4):
            outs.append(_local(eval_step(tf.constant(xb))))
        return tf.concat(outs, axis=0)

    # Estatisticas de BN: variaveis ON_READ atualizadas localmente com o lote de cada
    # worker. Antes de avaliar (e de guardar o melhor estado), todas viram a MEDIA entre
    # os workers -- read_value() em contexto cross-replica faz o all-reduce MEAN. Mesma
    # semantica do motor PyTorch (sync_buffers). Fora das janelas medidas.
    bn_vars = [v for v in model.weights if "moving_mean" in v.name or "moving_variance" in v.name]

    @tf.function
    def _sync_bn():
        for v in bn_vars:
            v.assign(v.read_value())

    def sync_bn():
        if world > 1:
            _sync_bn()

    def seed_of(step):
        return tf.constant([int(args.seed) * 1000 + rank, int(step)], dtype=tf.int64)

    eval_zeros = np.zeros(max(len(va_y), len(te_y)), np.float32)
    build_s = time.time() - t0

    # ---- entrada distribuida (pre-busca para o device)
    def all_batches():
        for ep in range(args.epochs):
            for idx in sampler.epoch_indices(ep)[:steps]:
                yield idx

    def gen():
        for _slot, xb, yb in BatchProducer(tr_x, tr_y, all_batches(), depth=4):
            yield xb, yb

    sig = (tf.TensorSpec((B, S, S, 3), tf.uint8), tf.TensorSpec((B,), tf.float32))
    dopts = tf.distribute.InputOptions(experimental_fetch_to_device=True)

    def ds_fn(ctx):
        return tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(2)

    dist_ds = strategy.distribute_datasets_from_function(ds_fn, options=dopts)

    # ---- aquecimento (tracing/XLA/autotune) fora das janelas, igual ao PyTorch.
    # Usa uma entrada distribuida com a MESMA assinatura da real: com tensores
    # comuns o train_step seria retracado no 1o passo medido.
    wb = sampler.epoch_indices(10 ** 6)[:2]

    def warm_gen():
        for idx in wb:
            yield np.take(tr_x, idx, axis=0), tr_y[idx].astype(np.float32)

    warm_ds = strategy.distribute_datasets_from_function(
        lambda ctx: tf.data.Dataset.from_generator(warm_gen, output_signature=sig), options=dopts)
    t0 = time.time()
    snap = [_local(v).numpy() for v in model.weights]
    for i, (xb, yb) in enumerate(warm_ds):
        train_step(xb, yb, seed_of(10 ** 9 + i), tf.constant(0.0, tf.float32))
    for v, val in zip(model.weights, snap):
        v.assign(val)
    for v in opt.variables:
        v.assign(tf.zeros_like(v))
    nf_acc.assign(0); loss_acc.assign(0.0); gn_acc.assign(0.0); gn_mx.assign(0.0)
    del snap
    va_idx, _ = eval_shard(len(va_y), B, world, rank)
    te_idx, _ = eval_shard(len(te_y), B, world, rank)
    # tracing/XLA dos formatos de avaliacao: lote cheio e os ultimos lotes de val e teste
    predict(va_x, [va_idx[0], va_idx[-1]])
    predict(te_x, [te_idx[-1]])
    sync_bn()
    barrier()
    warmup_s = time.time() - t0
    log(f"[aquecimento] {warmup_s:.1f}s (tracing/XLA fora das janelas medidas)")

    class Window:
        def begin(self):
            barrier()
            self.t0 = time.perf_counter()
            self.scope = EnergyScope(tele, sync=False).start() if meter else None
            return self

        def end(self):
            barrier()
            el = time.perf_counter() - self.t0
            s = self.scope
            if s is not None:
                s.stop()
            n = (s.tele.n_gpus if s.energy_j is not None else 0) if s else 0
            e, n, pw, ut, mu = allreduce([(s.energy_j or 0.0) if s else 0.0, n,
                                          (s.avg_power_w or 0.0) if s else 0.0,
                                          ((s.avg_util_pct or 0.0) * n) if s else 0.0,
                                          ((s.avg_mem_util_pct or 0.0) * n) if s else 0.0])
            (pk,) = allreduce([(s.peak_mem_mb or 0.0) if s else 0.0], "max")
            return dict(elapsed=el, energy=e, gpus=int(n), power=pw, util=(ut / n if n else None),
                        mem_util=(mu / n if n else None), peak_mem=pk)

    # ---- potencia ociosa
    idle_w = None
    if args.idle_seconds > 0:
        barrier()
        sc = EnergyScope(tele, sync=False).start() if meter else None
        time.sleep(args.idle_seconds)
        if sc:
            sc.stop()
        e, el = allreduce([(sc.energy_j or 0.0) if sc else 0.0, sc.elapsed_s if (sc and main_rank) else 0.0])
        idle_w = e / el if el else None
        log(f"[ocioso] {idle_w:.1f} W somando as GPUs do job" if idle_w else "[ocioso] sem leitura")

    # ---- treino
    csvlog = CsvLog(res / f"{args.model}-{args.run_id}.csv", main_rank)
    lrlog = LrLog(res / "lr_steps.csv", main_rank and args.log_lr_steps)
    val_scores_all = np.zeros((args.epochs, len(va_y)), dtype=np.float32) if main_rank else None
    best = dict(auc=-1.0, epoch=-1, w=None, thr=float("nan"))
    win = Window()
    it = iter(dist_ds)
    gstep = 0
    nonfinite_total = 0
    nan_streak = 0
    t_train0 = None
    for ep in range(args.epochs):
        nf_acc.assign(0); loss_acc.assign(0.0); gn_acc.assign(0.0); gn_mx.assign(0.0)
        lr_start = sched(gstep)
        w = win.begin()
        if t_train0 is None:
            t_train0 = w.t0
        for _ in range(steps):
            xb, yb = next(it)
            lr = sched(gstep)
            train_step(xb, yb, seed_of(gstep), tf.constant(lr, tf.float32))
            lrlog.add(gstep, ep, lr)
            gstep += 1
        tw = w.end()
        nf = int(nf_acc.numpy())
        nonfinite_total += nf
        tr_loss = float(loss_acc.numpy()) / max(1, steps - nf)
        gnm = float(gn_acc.numpy()) / max(1, steps - nf)
        gnx = float(gn_mx.numpy())
        lr_applied = float(_local(opt.learning_rate).numpy()) if hasattr(opt.learning_rate, "numpy") else lr
        if abs(lr_applied - lr) > 1e-6 * max(1.0, abs(lr)) + 1e-12:
            print(f"[ATENCAO] LR do otimizador ({lr_applied:.6e}) != escalonador ({lr:.6e})", flush=True)
        if nf == steps:
            raise SystemExit(f"[ABORTA] todos os {steps} passos da epoca {ep} foram nao finitos")

        if ep == 0:
            ntr = train_step.experimental_get_tracing_count()
            log(f"[tracing] train_step tracado {ntr}x" + ("" if ntr == 1 else
                " -- ATENCAO: retrace dentro da 1a janela de treino"))
        sync_bn()
        w = win.begin()
        local = predict(va_x, va_idx)
        vw = w.end()
        s_all = gather_scores(local)[:len(va_y)]
        auc = roc_auc(va_y, s_all)
        thr95, sens_thr, spec95 = threshold_at_sensitivity(va_y, s_all, 0.95)
        m = binary_metrics(va_y, s_all, 0.5)
        if main_rank:
            val_scores_all[ep] = s_all
        nan_streak = nan_streak + 1 if not np.isfinite(auc) else 0
        if nan_streak >= 3:
            raise SystemExit(f"[ABORTA] AUC de validacao NaN por {nan_streak} epocas seguidas (modelo divergiu)")
        if auc > best["auc"]:
            best.update(auc=auc, epoch=ep, thr=thr95, w=[_local(v).numpy() for v in model.weights])
        csvlog.row(dict(
            epoch=ep, stage="finetune", train_loss=tr_loss,
            train_throughput_img_s=steps * GB / tw["elapsed"], train_elapsed_s=tw["elapsed"],
            train_gpu_mem_peak_mb=tw["peak_mem"], train_energy_j=tw["energy"], train_avg_power_w=tw["power"],
            train_gpu_util_pct=tw["util"], train_mem_util_pct=tw["mem_util"],
            train_busy_time_s=(tw["elapsed"] * tw["util"] / 100.0) if tw["util"] is not None else None,
            val_loss=bce_loss_np(va_y, s_all), val_auc=auc, val_precision=m["precision"], val_f1=m["f1"],
            val_sens=m["sens"], val_spec=m["spec"], val_spec_at_sens95=spec95, val_thr_sens95=thr95,
            val_sens_at_thr=sens_thr, val_elapsed_s=vw["elapsed"], val_gpu_mem_peak_mb=vw["peak_mem"],
            val_energy_j=vw["energy"], val_avg_power_w=vw["power"],
            lr=lr, lr_start=lr_start, train_steps=steps, train_images=steps * GB,
            train_nonfinite_steps=nf, train_grad_norm_mean=gnm, train_grad_norm_max=gnx,
            energy_gpus_counted=tw["gpus"], best_epoch=best["epoch"]))
        lrlog.flush()
        log(epoch_summary(ep, args.epochs, tr_loss, steps * GB / tw["elapsed"], auc, lr, nf, tw["elapsed"]))
        if main_rank and (ep % 10 == 9 or ep == args.epochs - 1):
            np.save(res / "val_scores_by_epoch.npy", val_scores_all[:ep + 1])
    total_train_s = time.perf_counter() - t_train0

    # ---- teste com o melhor estado
    for v, val in zip(model.weights, best["w"]):
        v.assign(val)
    # pesos do melhor estado, so se pedido (explicabilidade: v2/xai/README.md)
    _wout = os.environ.get("HCPA_WEIGHTS_OUT", "").strip()
    if _wout and main_rank:
        np.savez(_wout, epoca=best["epoch"], nomes=np.array([v.name for v in model.weights]),
                 **{f"w{i:04d}": val for i, val in enumerate(best["w"])})
        log(f"[pesos] melhor estado (epoca {best['epoch']}) salvo em {_wout}")
    w = win.begin()
    local = predict(te_x, te_idx)
    tw = w.end()
    s_te = gather_scores(local)[:len(te_y)]
    te_auc = roc_auc(te_y, s_te)
    m = binary_metrics(te_y, s_te, 0.5)
    _, _, te_spec95_oracle = threshold_at_sensitivity(te_y, s_te, 0.95)
    mv = binary_metrics(te_y, s_te, best["thr"]) if np.isfinite(best["thr"]) else {}
    if main_rank:
        np.save(res / "val_labels.npy", va_y)
        save_scores(res / "scores_test.csv", te_names, te_y, s_te)
        save_scores(res / "scores_val_best.csv", va_names, va_y, val_scores_all[best["epoch"]])
        save_roc(res / f"{args.dataset}-{args.run_id}-thresholds.csv", te_y, s_te)

    if run_scope is not None:
        run_scope.stop()
    run_e, run_n = allreduce([(run_scope.energy_j or 0.0) if run_scope else 0.0,
                              (run_scope.tele.n_gpus if run_scope else 0)])
    run_el = time.time() - t_proc0
    if main_rank:
        write_json(res / "run_meta.json", dict(
            approach=args.approach, framework="tensorflow", args=vars(args), world=world,
            local_world=local_world, nodes=world // max(1, local_world), global_batch=GB,
            images_per_epoch=imgs_epoch, steps_per_epoch=steps, total_steps=total_steps,
            warmup_steps=warm, lr_scale_factor=factor, peak_lr=peak, min_lr=peak * args.min_lr_ratio,
            params_m=n_params / 1e6, decode_s=decode_s, data_load_s=data_s, build_s=build_s,
            warmup_s=warmup_s, idle_power_w=idle_w, total_train_time_s=total_train_s, numa_pin=numa,
            run_elapsed_s=run_el, run_energy_j=run_e, nonfinite_steps_total=nonfinite_total,
            best_epoch=best["epoch"], best_val_auc=best["auc"], val_thr_sens95=best["thr"],
            test_auc=te_auc, test_sens_at_valthr=mv.get("sens"), test_spec_at_valthr=mv.get("spec"),
            tf=tf.__version__, keras=keras_version, strategy="MultiWorkerMirroredStrategy/NCCL",
            processes_per_gpu=1))
    # a linha final_test define 'execucao completa': so depois do run_meta.json
    csvlog.row(dict(
        epoch=args.epochs, stage="final_test", test_auc=te_auc, test_precision=m["precision"],
        test_f1=m["f1"], test_sens=m["sens"], test_spec=m["spec"], test_spec_at_sens95=te_spec95_oracle,
        test_thr_from_val=best["thr"], test_sens_at_valthr=mv.get("sens"), test_spec_at_valthr=mv.get("spec"),
        test_throughput_img_s=len(te_y) / tw["elapsed"], test_elapsed_s=tw["elapsed"],
        test_gpu_mem_peak_mb=tw["peak_mem"], test_energy_j=tw["energy"], test_avg_power_w=tw["power"],
        lr=sched(gstep - 1), total_train_time_s=total_train_s, best_epoch=best["epoch"],
        energy_gpus_counted=int(run_n), run_energy_j=run_e, run_elapsed_s=run_el, idle_power_w=idle_w))
    if main_rank:
        print(f"[final] testAUC={te_auc:.4f} melhor_epoca={best['epoch']} valAUC={best['auc']:.4f} "
              f"sens/spec@limiar_val={mv.get('sens', float('nan')):.3f}/{mv.get('spec', float('nan')):.3f} "
              f"treino={total_train_s:.0f}s energia_exec={run_e / 3.6e6:.4f} kWh", flush=True)
    barrier()


if __name__ == "__main__":
    main()
