#!/usr/bin/env python3
"""Mapas de atribuicao + oclusao de UMA versao TensorFlow treinada pelo motor v2.

  python3 /v2/xai/mapas_tf.py --abordagem tensorflow_opt --pesos /v2/xai/pesos/tensorflow_opt_gh200.npz \
      --saida /v2/xai/saida/mapas_tensorflow_opt_gh200.npz [--max_olhos 3] [--sem_pesos]

Mesma rede do motor TF (InceptionV3 Keras sem topo, pooling medio, Dropout, Dense(1) FP32),
avaliada em FP32 com os pesos do melhor estado salvos no treino (HCPA_WEIGHTS_OUT, ver
patch_tf.py). Grad-CAM na saida de `mixed10` (8x8), o equivalente do Mixed_7c do timm.
Mesma oclusao e mesmo formato de saida de mapas_pt.py.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf                                      # noqa: E402

try:
    import tf_keras as keras                                 # o motor usa o Keras 2 (tf_keras)
except ImportError:                                          # pragma: no cover
    from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum as C                                            # noqa: E402


def _arg(toks, nome, padrao):
    return toks[toks.index(nome) + 1] if nome in toks else padrao


def monta(abordagem: str, pesos: str | None):
    toks = C.args_da_abordagem(abordagem)
    modelo, lado = _arg(toks, "--model", "inceptionv3"), int(_arg(toks, "--img_size", "299"))
    if modelo != "inceptionv3":
        raise SystemExit(f"mapas_tf: modelo {modelo} nao suportado")
    keras.mixed_precision.set_global_policy("float32")
    base = keras.applications.InceptionV3(include_top=False, weights=None if pesos else "imagenet",
                                          input_shape=(lado, lado, 3), pooling="avg")
    x = keras.layers.Dropout(float(_arg(toks, "--head_dropout", "0")))(base.output)
    out = keras.layers.Dense(1, dtype="float32")(x)
    model = keras.Model(base.input, out)
    epoca = -1
    if pesos:
        d = np.load(pesos, allow_pickle=False)
        n = len(model.weights)
        ws = [d[f"w{i:04d}"] for i in range(n)]
        if f"w{n:04d}" in d.files:
            raise SystemExit(f"{pesos} tem mais pesos que o modelo ({n})")
        tira = lambda s: re.sub(r"_\d+(?=[/:])", "", s)          # noqa: E731 (dense_1 -> dense)
        for v, val, nome in zip(model.weights, ws, d["nomes"]):
            if tuple(v.shape) != val.shape:
                raise SystemExit(f"forma diferente em {v.name}: {tuple(v.shape)} x {val.shape}")
            if tira(v.name) != tira(str(nome)):
                print(f"[aviso] nome {v.name} x {nome} (mesma forma; seguindo pela ordem)")
            v.assign(val)
        epoca = int(d["epoca"])
    return model, lado, epoca


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abordagem", required=True)
    ap.add_argument("--pesos", default="")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--max_olhos", type=int, default=0)
    ap.add_argument("--sem_pesos", action="store_true")
    a = ap.parse_args()
    if not a.sem_pesos and not a.pesos:
        raise SystemExit("--pesos obrigatorio (ou --sem_pesos para teste)")
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    t0 = time.time()
    model, lado, epoca = monta(a.abordagem, None if a.sem_pesos else a.pesos)
    grad_model = keras.Model(model.inputs, [model.get_layer("mixed10").output, model.output])

    def tensor(raw):
        return tf.constant(C.normaliza(raw, "inceptionv3")[None])

    def prob(raw):
        return float(tf.sigmoid(model(tensor(raw), training=False))[0, 0])

    stems = C.olhos()
    if a.max_olhos:
        stems = stems[:a.max_olhos]
    gc, p, p0, ples, pctr = [], [], [], [], []
    for i, s in enumerate(stems):
        raw = C.imagem(s, lado)
        with tf.GradientTape() as fita:
            act, logit = grad_model(tensor(raw), training=False)
            alvo = logit[:, 0]
        grad = fita.gradient(alvo, act)                                  # [1,H,W,C]
        w = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
        gc.append(tf.nn.relu(tf.reduce_sum(w * act, -1))[0].numpy())
        p.append(float(tf.sigmoid(logit)[0, 0]))
        r512 = C.imagem(s, C.EVAL)
        les, ctr = C.regioes_oclusao(s)
        p0.append(prob(C.redimensiona(r512, lado)))
        ples.append(prob(C.redimensiona(C.apaga(r512, les), lado)))
        pctr.append(float(np.mean([prob(C.redimensiona(C.apaga(r512, c), lado)) for c in ctr]))
                    if ctr else float("nan"))
        if i % 25 == 0:
            print(f"[mapas] {a.abordagem} {i + 1}/{len(stems)} p={p[-1]:.3f} "
                  f"p0={p0[-1]:.3f} p_les={ples[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    C.salva(Path(a.saida), stems=np.array(stems), p=np.array(p), p0=np.array(p0), p_les=np.array(ples),
            p_ctr=np.array(pctr), gradcam=np.stack(gc), abordagem=a.abordagem, modelo="inceptionv3",
            lado=lado, epoca=epoca, framework="tf", pesos=a.pesos or "sem_pesos")
    print(f"[ok] {a.abordagem}: {len(stems)} olhos, grade {gc[0].shape}, epoca {epoca}, "
          f"{time.time() - t0:.0f}s -> {a.saida}")


if __name__ == "__main__":
    main()
