#!/usr/bin/env python3
"""Generalizacao entre bases, comparacao JUSTA: mesmo numero de imagens de treino e TensorFlow incluido.

Modelos (1 execucao por versao, receita e semente do run_0 da bateria, 1 GPU, GH200), 7 versoes x
3 bases de treino:
  hcpa     HCPA (9.350 imagens de treino)      v2/cruzado/pesos/<abordagem>_hcpa_gh200.(pt|npz)
  ddr      DDR/EyePACS completa (59.956)       v2/xai/pesos/<abordagem>_gh200.(pt|npz)
  ddr9350  DDR/EyePACS, 9.350 do treino        v2/cruzado/pesos/<abordagem>_ddr9350_gh200.(pt|npz)
           (v2/cruzado/subconjunto_ddr.py; validacao e teste do DDR/EyePACS inteiros)
Cada modelo gera escores na validacao e no teste das DUAS bases (HCPA e DDR/EyePACS completa).

  PyTorch: o mesmo codigo de inferencia.py (infere), so com mais bases de treino e outra pasta.
  TensorFlow: rede montada como no motor (train_tf.py: InceptionV3 Keras sem topo, pooling medio,
    Dropout, Dense(1) FP32), politica de precisao da receita (mixed_bfloat16 no TF opt, FP32 com
    TF32 liberado -- o default do TF -- no TF base), XLA na avaliacao quando a receita compila,
    mesma normalizacao ((x/255 - 0,5)/0,5), mesmo cache decodificado (data_cache) e lotes de 96
    como a avaliacao do motor.
  Metricas: inferencia.metricas_do_par, o MESMO codigo do teste cruzado original.

Escores em v2/cruzado/saida/justo/; tabelas em v2/cruzado/saida/metricas_justo.json e
RESULTADO_JUSTO.md (metricas.json e RESULTADO.md originais ficam intocados).

  (container pt, no com GPU)  python3 /v2/cruzado/inferencia_justo.py --pt --cache /cc/dados
  (container tf, no com GPU)  python3 /v2/cruzado/inferencia_justo.py --tf --cache /cc/dados
  (container pt, sem GPU)     python3 /v2/cruzado/inferencia_justo.py --metricas
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
V2 = AQUI.parent
for p in (V2 / "engine", V2 / "xai", AQUI):
    sys.path.insert(0, str(p))
import inferencia as I                                          # noqa: E402

VERSOES_TF = ("tensorflow_base", "tensorflow_opt")
VERSOES_PT = I.VERSOES
VERSOES = VERSOES_TF + VERSOES_PT
NOME = dict(I.NOME, tensorflow_base="TF base", tensorflow_opt="TF opt.")
TREINOS = ("hcpa", "ddr", "ddr9350")
BASE_DO_TREINO = {"hcpa": "hcpa", "ddr": "ddr", "ddr9350": "ddr"}      # validacao que fixa o limiar
ROTULO_TREINO = {"hcpa": "HCPA", "ddr": "DDR completa", "ddr9350": "DDR 9.350"}
ROTULO_AVAL = {"hcpa": "HCPA", "ddr": "DDR/EyePACS"}
# dataset e diretorio do treino de cada modelo (escores do proprio motor no teste da base de treino)
TREINO_DIR = {"hcpa": (AQUI / "treino", "all-tfrec-v2"), "ddr": (V2 / "xai" / "treino", "ddr_eyepacs"),
              "ddr9350": (AQUI / "treino", "ddr_eyepacs_9350")}
SAIDA = AQUI / "saida"
PASTA = SAIDA / "justo"
ARCH = "gh200"


def fw(ap):
    return "tf" if ap.startswith("tensorflow") else "pt"


def pesos(ap, treino, arch=ARCH):
    ext = "npz" if fw(ap) == "tf" else "pt"
    if treino == "ddr":
        return V2 / "xai" / "pesos" / f"{ap}_{arch}.{ext}"
    return AQUI / "pesos" / f"{ap}_{treino}_{arch}.{ext}"


def arq(ap, treino, aval):
    return I.arq_escores(ap, treino, aval, PASTA)


# --------------------------------------------------------------------------- TensorFlow (GPU)
def receita_tf(ap):
    from common import build_parser
    import comum as C
    a = build_parser("tensorflow").parse_args(["--approach", ap, "--data_dir", "-", "--results_dir", "-"]
                                              + C.args_da_abordagem(ap))
    if a.model != "inceptionv3":
        raise SystemExit(f"{ap}: modelo {a.model} nao suportado")
    return a


def monta_tf(a, w):
    """Rede do motor TF com os pesos do melhor estado; devolve (passo de avaliacao uint8 -> escore, epoca)."""
    import tensorflow as tf
    keras = tf.keras                                   # tf_keras (Keras 2), como no motor
    tira = lambda s: re.sub(r"_\d+(?=[/:])", "", s)    # noqa: E731  (dense_1 -> dense)
    S, bf16, jit = a.img_size, a.precision == "bf16", bool(a.compile)
    keras.backend.clear_session()
    keras.mixed_precision.set_global_policy("mixed_bfloat16" if bf16 else "float32")
    base = keras.applications.InceptionV3(include_top=False, weights=None, input_shape=(S, S, 3), pooling="avg")
    x = keras.layers.Dropout(a.head_dropout)(base.output)
    out = keras.layers.Dense(1, dtype="float32")(x)
    model = keras.Model(base.input, out)
    d = np.load(w, allow_pickle=False)
    n = len(model.weights)
    if f"w{n - 1:04d}" not in d.files or f"w{n:04d}" in d.files:
        raise SystemExit(f"{w}: numero de pesos diferente do modelo ({n})")
    for i, (v, nome) in enumerate(zip(model.weights, d["nomes"])):
        val = d[f"w{i:04d}"]
        if tuple(v.shape) != val.shape or tira(v.name) != tira(str(nome)):
            raise SystemExit(f"{w}: peso {i} {v.name}{tuple(v.shape)} x {nome}{val.shape}")
        v.assign(val)
    mean = tf.constant((0.5, 0.5, 0.5), tf.float32)        # train_tf.NORM["inceptionv3"]
    std = tf.constant((0.5, 0.5, 0.5), tf.float32)

    @tf.function(jit_compile=jit)
    def eval_fwd(x):                                       # = train_tf.eval_fwd
        return tf.sigmoid(tf.cast(model(x, training=False), tf.float32))[:, 0]

    @tf.function
    def eval_step(xu8):                                    # = train_tf.augment(train=False) + eval_fwd
        return eval_fwd((tf.cast(xu8, tf.float32) / 255.0 - mean) / std)

    return (lambda xb: eval_step(tf.constant(xb)).numpy()), int(d["epoca"])


def infere_tf(args):
    from data_cache import build_split, load_split

    # Decodificacao ANTES de importar o TF (como o motor, que decodifica num subprocesso limpo):
    # os workers (fork) importam o example_pb2 do pacote tfrecord, que colide com os protos do TF.
    receitas = {ap: receita_tf(ap) for ap in args.abordagens}
    for a in receitas.values():
        for b in I.BASES.values():
            for sp in ("val", "test"):
                build_split(f"{args.dados}/{b}", b, sp, a.img_size, args.cache, log=print)
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise SystemExit("[tf] nenhuma GPU visivel")
    tf.config.set_visible_devices(gpus[0], "GPU")
    tf.config.experimental.set_memory_growth(gpus[0], True)
    PASTA.mkdir(parents=True, exist_ok=True)
    for ap, a in receitas.items():
        S, jit = a.img_size, bool(a.compile)
        for treino in TREINOS:
            w = pesos(ap, treino)
            if not w.exists():
                print(f"[justo] SEM PESOS: {w}", flush=True)
                continue
            passo, epoca = monta_tf(a, w)
            for aval, b in I.BASES.items():
                res = {"epoca": epoca, "lado": S, "precisao": a.precision}
                for sp in ("val", "test"):
                    xs, y, _ = load_split(b, sp, S, args.cache)
                    s = np.empty(len(y), dtype=np.float32)
                    for i in range(0, len(y), args.lote):
                        xb = np.ascontiguousarray(xs[i:i + args.lote])
                        s[i:i + len(xb)] = passo(xb)
                    res[f"{sp}_s"], res[f"{sp}_y"] = s, np.asarray(y, dtype=np.float32)
                np.savez(arq(ap, treino, aval), **res)
                print(f"[justo] {ap} treino={treino} aval={aval} ok (epoca {epoca}, {a.precision}, xla={jit})",
                      flush=True)
            del passo


# --------------------------------------------------------------------------- conferencias
def escores_do_motor(ap, treino):
    """scores_test.csv do proprio treino (teste da base de treino, melhor epoca), se houver."""
    raiz, ds = TREINO_DIR[treino]
    f = sorted(raiz.glob(f"{ap}/*_1gpu_{ds}/run_0/scores_test.csv"))
    if not f:
        return None
    r = list(csv.DictReader(open(f[0])))
    return np.array([float(x["score"]) for x in r]), np.array([float(x["label"]) for x in r])


def conferencias(linhas):
    out = []
    # (1) escores da inferencia x escores do motor no teste da base de treino
    for ap in VERSOES:
        for treino in TREINOS:
            f = arq(ap, treino, BASE_DO_TREINO[treino])
            m = escores_do_motor(ap, treino)
            if not f.exists() or m is None:
                continue
            z = np.load(f)
            s, y = m
            if len(s) != len(z["test_s"]) or not np.array_equal(y, z["test_y"]):
                out.append(dict(tipo="motor", abordagem=ap, treino=treino, erro="ordem/rotulos diferentes"))
                continue
            from common import roc_auc
            out.append(dict(tipo="motor", abordagem=ap, treino=treino,
                            max_dif=float(np.abs(s - z["test_s"]).max()),
                            auc_motor=roc_auc(y, s), auc_inferencia=roc_auc(z["test_y"], z["test_s"])))
    # (2) PyTorch recalculado x escores do teste cruzado original (v2/cruzado/saida/escores_*)
    orig = {(l["abordagem"], l["treino"], l["aval"]): l for l in json.load(open(SAIDA / "metricas.json"))}
    for ap in VERSOES_PT:
        for treino in ("hcpa", "ddr"):
            for aval in I.BASES:
                fa, fn = I.arq_escores(ap, treino, aval), arq(ap, treino, aval)
                if not (fa.exists() and fn.exists()):
                    continue
                za, zn = np.load(fa), np.load(fn)
                dif = max(float(np.abs(za[k] - zn[k]).max()) for k in ("val_s", "test_s"))
                nova = next(l for l in linhas if (l["abordagem"], l["treino"], l["aval"]) == (ap, treino, aval))
                velha = orig.get((ap, treino, aval), {})
                chaves = ("auc", "sens", "espec", "fp_1000", "fn_1000", "espec_recal")
                out.append(dict(tipo="original", abordagem=ap, treino=treino, aval=aval, max_dif=dif,
                                metricas_iguais=all(velha.get(k) == nova[k] for k in chaves)))
    return out


# --------------------------------------------------------------------------- metricas (CPU)
def metricas():
    linhas = []
    for ap in VERSOES:
        for treino in TREINOS:
            for aval in I.BASES:
                f = arq(ap, treino, aval)
                if not f.exists():
                    print(f"[justo] faltam escores: {f.name}")
                    continue
                z = np.load(f)
                fo = np.load(arq(ap, treino, BASE_DO_TREINO[treino]))     # validacao da base de treino
                linhas.append(dict(abordagem=ap, framework=fw(ap), treino=treino, aval=aval,
                                   epoca=int(z["epoca"]), **I.metricas_do_par(z, fo)))
    conf = conferencias(linhas)
    SAIDA.mkdir(parents=True, exist_ok=True)
    (SAIDA / "metricas_justo.json").write_text(json.dumps(dict(linhas=linhas, conferencias=conf), indent=1))

    def num(v, casas=1):
        return f"{v:.{casas}f}".replace(".", ",")

    def pct(v):
        return num(100 * v)

    def nome(ap):
        return "**TF base** (baseline)" if ap == "tensorflow_base" else NOME[ap]

    def mil(n):
        return f"{n:,}".replace(",", ".")

    sub = json.load(open(AQUI / "subconjunto_ddr9350.json"))
    st, ct = sub["subconjunto"], sub["treino_completo"]
    out = ["# Generalizacao entre bases -- comparacao justa (mesmo numero de imagens de treino)", "",
           "1 execucao por versao, GH200, 1 GPU, receita e semente do run_0 da bateria. Bases de treino: "
           f"HCPA (9.350 imagens), DDR/EyePACS completa ({mil(ct['imagens'])} imagens) e DDR 9.350, um subconjunto "
           f"estratificado do treino do DDR/EyePACS com {mil(st['imagens'])} imagens ({mil(st['positivos'])} "
           f"positivas, prevalencia de {num(100 * st['prevalencia'])}% contra {num(100 * ct['prevalencia'])}% no "
           "treino completo; v2/cruzado/subconjunto_ddr9350.json). HCPA e DDR 9.350 tem 9.216 imagens e 96 passos "
           "por epoca, o mesmo total de atualizacoes. Validacao e teste do DDR/EyePACS sao sempre os completos.",
           "",
           "Teste da base de avaliacao. Limiar de 95% de sensibilidade fixado na VALIDACAO da base de TREINO "
           "(DDR 9.350 usa a validacao do DDR/EyePACS); 'recal.' = limiar refeito na validacao da base de "
           "avaliacao. FP/FN por 1.000 imagens rastreadas.", "",
           "| versao | base de treino | base de avaliacao | AUC (%) | sens. (%) | espec. (%) | FP/1000 | FN/1000 "
           "| espec. recal. (%) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for l in linhas:
        out.append(f"| {nome(l['abordagem'])} | {ROTULO_TREINO[l['treino']]} | {ROTULO_AVAL[l['aval']]} | "
                   f"{pct(l['auc'])} | {pct(l['sens'])} | {pct(l['espec'])} | {l['fp_1000']:.0f} | "
                   f"{l['fn_1000']:.0f} | {pct(l['espec_recal'])} |")
    # resumo: AUC por versao e direcao
    idx = {(l["abordagem"], l["treino"], l["aval"]): l for l in linhas}
    cols = [(t, a) for t in TREINOS for a in I.BASES]
    out += ["", "## Resumo: AUC (%) no teste", "",
            "| versao | " + " | ".join(f"{ROTULO_TREINO[t]} -> {ROTULO_AVAL[a]}" for t, a in cols) + " |",
            "|---" * (len(cols) + 1) + "|"]
    for ap in VERSOES:
        out.append(f"| {nome(ap)} | " + " | ".join(pct(idx[(ap, t, a)]["auc"]) if (ap, t, a) in idx else "--"
                                                   for t, a in cols) + " |")
    # conferencias
    mot = [c for c in conf if c["tipo"] == "motor" and "max_dif" in c]
    ori = [c for c in conf if c["tipo"] == "original"]
    out += ["", "## Conferencias", ""]
    if mot:
        pior = max(mot, key=lambda c: c["max_dif"])
        out.append(f"- Escores desta inferencia x escores gravados pelo proprio motor no teste da base de treino "
                   f"(scores_test.csv da melhor epoca), {len(mot)} modelos: maior diferenca absoluta "
                   f"{pior['max_dif']:.1e} ({NOME[pior['abordagem']]}, {ROTULO_TREINO[pior['treino']]}).")
        for c in mot:
            out.append(f"  - {NOME[c['abordagem']]} / {ROTULO_TREINO[c['treino']]}: max |dif| {c['max_dif']:.1e}; "
                       f"AUC motor {num(100 * c['auc_motor'], 3)} x inferencia {num(100 * c['auc_inferencia'], 3)}")
    for c in conf:
        if "erro" in c:
            out.append(f"- ATENCAO {NOME[c['abordagem']]} / {ROTULO_TREINO[c['treino']]}: {c['erro']}")
    if ori:
        iguais = sum(c["metricas_iguais"] for c in ori)
        out.append(f"- PyTorch recalculado x teste cruzado original (saida/escores_*): {len(ori)} pares "
                   f"modelo/base, maior diferenca de escore {max(c['max_dif'] for c in ori):.1e}; metricas "
                   f"identicas em {iguais} de {len(ori)}.")
    (SAIDA / "RESULTADO_JUSTO.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pt", action="store_true")
    g.add_argument("--tf", action="store_true")
    g.add_argument("--metricas", action="store_true")
    p.add_argument("--abordagens", default="")
    p.add_argument("--dados", default="/hcpa/data")
    p.add_argument("--cache", default="/cc/dados")
    p.add_argument("--lote", type=int, default=0, help="PT: 128 (inferencia.py); TF: 96 (avaliacao do motor)")
    a = p.parse_args()
    if a.pt:
        a.abordagens = [x for x in a.abordagens.split(",") if x] or list(VERSOES_PT)
        a.lote = a.lote or 128
        I.infere(a, treinos=TREINOS, pesos_fn=pesos, pasta=PASTA)
    elif a.tf:
        a.abordagens = [x for x in a.abordagens.split(",") if x] or list(VERSOES_TF)
        a.lote = a.lote or 96
        infere_tf(a)
    else:
        metricas()


if __name__ == "__main__":
    main()
