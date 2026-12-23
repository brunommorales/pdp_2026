#!/usr/bin/env python3
"""Subconjunto do TREINO do DDR/EyePACS com o mesmo tamanho do treino do HCPA (9.350 imagens).

Comparacao justa entre bases: com 9.350 imagens de treino e lote 96, os dois treinos tem
9.216 imagens por epoca (96 passos) e o mesmo numero total de atualizacoes (common.epoch_geometry).

Sorteio (semente fixa, so no split de TREINO; validacao e teste do DDR/EyePACS ficam inteiros):
  * unidade de sorteio = PACIENTE quando a imagem tem identificador de paciente (EyePACS:
    "<id>_left|right"; os dois olhos entram ou saem juntos) e IMAGEM quando nao tem (DDR e as
    imagens EyePACS de nome hexadecimal, que nao trazem paciente);
  * estratos = (fonte, imagens da unidade, positivos da unidade); alocacao proporcional ao
    numero de imagens de cada estrato, com as unidades de uma imagem fechando exatamente
    9.350 imagens e round(9.350 x prevalencia) positivos -- mantem a prevalencia e a mistura
    DDR/EyePACS do treino completo.

Saidas:
  v2/cruzado/subconjunto_ddr9350.csv   lista das imagens sorteadas (e de onde vieram)
  v2/cruzado/subconjunto_ddr9350.json  como foi sorteado + contagens por classe e estrato
  <destino>/                           variante de dataset que o motor le sem mudanca:
      train*.tfrec(.idx) com os registros sorteados copiados byte a byte do original;
      val*/test* sao ligacoes fisicas (hard links) para os arquivos do ddr_eyepacs
      (feitas fora do container: ver --verifica); provenance.csv.

  (no container pt, no login)  v2/tools/incontainer.sh pt python3 /v2/cruzado/subconjunto_ddr.py --gera
  (depois dos hard links)      v2/tools/incontainer.sh pt python3 /v2/cruzado/subconjunto_ddr.py --verifica
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "engine"))
from data_cache import _entries, _fingerprint, _read_record, split_files   # noqa: E402

N_ALVO = 9350                    # = treino do HCPA (all-tfrec-v2)
SEMENTE = 20261124
POR_SHARD = 100
LISTA = AQUI / "subconjunto_ddr9350.csv"
META = AQUI / "subconjunto_ddr9350.json"
NOVO_NOME = "ddr_eyepacs_9350"
RE_PAC = re.compile(r"^(\d+)_(left|right)\.", re.IGNORECASE)


def le_exemplo(dados: bytes):
    from tfrecord import example_pb2
    ex = example_pb2.Example()
    ex.ParseFromString(dados)
    f = ex.features.feature
    return f["image_name"].bytes_list.value[0].decode(), int(f["retinopatia"].int64_list.value[0])


def registro_bruto(fh, off):
    """Registro TFRecord inteiro (comprimento + CRC + dados + CRC), sem reinterpretar."""
    fh.seek(off)
    cab = fh.read(12)
    n = struct.unpack("<Q", cab[:8])[0]
    return cab + fh.read(n + 4)


def treino_original(orig: Path):
    """Imagens do treino na ORDEM em que o motor as carrega (split_files + .idx)."""
    prov = collections.defaultdict(list)
    for r in csv.DictReader(open(orig / "provenance.csv")):
        if r["split"] == "train":
            prov[r["shard"]].append(r)
    out = []
    for f in split_files(str(orig), "train"):
        offs = [o for _, o in _entries([f])]
        linhas = prov[os.path.basename(f)]
        if len(linhas) != len(offs):
            raise SystemExit(f"{f}: {len(offs)} registros x {len(linhas)} linhas no provenance")
        with open(f, "rb") as fh:
            for k, (off, r) in enumerate(zip(offs, linhas)):
                nome, y = le_exemplo(_read_record(fh, off))
                if nome != r["imagem"] or y != int(r["retinopatia"]):
                    raise SystemExit(f"{f}#{k}: registro ({nome},{y}) x provenance ({r['imagem']},{r['retinopatia']})")
                m = RE_PAC.match(nome) if r["dataset"] == "eyepacs" else None
                out.append(dict(indice_motor=len(out), shard=os.path.basename(f), pos=k, offset=off,
                                imagem=nome, retinopatia=y, fonte=r["dataset"],
                                unidade=f"eyepacs_pac:{m.group(1)}" if m else f"imagem:{nome}"))
    return out


def sorteia(imgs):
    un = collections.defaultdict(list)
    for x in imgs:
        un[x["unidade"]].append(x)
    estratos = collections.defaultdict(list)
    for u, xs in un.items():
        estratos[(xs[0]["fonte"], len(xs), sum(x["retinopatia"] for x in xs))].append(u)
    n_tot = len(imgs)
    p_tot = sum(x["retinopatia"] for x in imgs)
    alvo_pos = int(round(N_ALVO * p_tot / n_tot))
    frac = N_ALVO / n_tot
    aloc = {}
    # unidades com 2+ imagens: arredonda o numero de unidades proporcional
    for k, us in estratos.items():
        if k[1] > 1:
            aloc[k] = int(round(len(us) * frac))
    resto_img = N_ALVO - sum(aloc[k] * k[1] for k in aloc)
    resto_pos = alvo_pos - sum(aloc[k] * k[2] for k in aloc)
    # unidades de 1 imagem fecham os totais exatos, por classe, com maiores restos
    for classe, alvo in ((1, resto_pos), (0, resto_img - resto_pos)):
        ks = sorted(k for k in estratos if k[1] == 1 and k[2] == classe)
        tam = {k: len(estratos[k]) for k in ks}
        ideal = {k: alvo * tam[k] / sum(tam.values()) for k in ks}
        base = {k: int(np.floor(ideal[k])) for k in ks}
        falta = alvo - sum(base.values())
        for k in sorted(ks, key=lambda k: -(ideal[k] - base[k]))[:falta]:
            base[k] += 1
        aloc.update(base)
    rng = np.random.default_rng(SEMENTE)
    escolhidas, tabela = [], []
    for k in sorted(estratos):
        us = sorted(estratos[k])
        sel = sorted(rng.choice(len(us), size=aloc[k], replace=False).tolist())
        for i in sel:
            escolhidas += un[us[i]]
        tabela.append(dict(fonte=k[0], imagens_por_unidade=k[1], positivos_por_unidade=k[2],
                           unidades_treino=len(us), unidades_sorteadas=aloc[k],
                           imagens_treino=len(us) * k[1], imagens_sorteadas=aloc[k] * k[1]))
    escolhidas.sort(key=lambda x: x["indice_motor"])
    assert len(escolhidas) == N_ALVO and sum(x["retinopatia"] for x in escolhidas) == alvo_pos
    return escolhidas, tabela


def contagem(xs):
    c = collections.Counter((x["fonte"], x["retinopatia"]) for x in xs)
    pos = sum(x["retinopatia"] for x in xs)
    return dict(imagens=len(xs), negativos=len(xs) - pos, positivos=pos, prevalencia=pos / len(xs),
                por_fonte={f"{f}_{'pos' if y else 'neg'}": n for (f, y), n in sorted(c.items())})


def gera(a):
    orig, dest = Path(a.orig), Path(a.destino)
    t0 = time.time()
    imgs = treino_original(orig)
    print(f"[subconjunto] treino original: {len(imgs)} imagens conferidas com o provenance ({time.time() - t0:.0f}s)")
    escolhidas, tabela = sorteia(imgs)
    dest.mkdir(parents=True, exist_ok=True)
    for f in dest.glob("train*"):
        f.unlink()
    hand, hashes = {}, {}
    try:
        for s0 in range(0, len(escolhidas), POR_SHARD):
            bloco = escolhidas[s0:s0 + POR_SHARD]
            nome = f"train{s0 // POR_SHARD:02d}-{len(bloco)}.tfrec"
            offs, h = [], hashlib.sha256()
            with open(dest / nome, "wb") as out:
                for j, x in enumerate(bloco):
                    fh = hand.get(x["shard"]) or hand.setdefault(x["shard"], open(orig / x["shard"], "rb"))
                    rb = registro_bruto(fh, x["offset"])
                    offs.append(out.tell())
                    out.write(rb)
                    h.update(rb)
                    x.update(indice_novo=s0 + j, shard_novo=nome)
            (dest / f"{nome}.idx").write_text("".join(f"{o}\n" for o in offs))
            hashes[nome] = h.hexdigest()
    finally:
        for fh in hand.values():
            fh.close()
    campos = ["indice_novo", "shard_novo", "indice_motor", "shard", "pos", "imagem", "retinopatia", "fonte", "unidade"]
    with open(LISTA, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(escolhidas)
    with open(dest / "provenance.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "shard", "imagem", "retinopatia", "dataset"])
        for x in escolhidas:
            w.writerow(["train", x["shard_novo"], x["imagem"], x["retinopatia"], x["fonte"]])
        for r in csv.DictReader(open(orig / "provenance.csv")):
            if r["split"] != "train":
                w.writerow([r["split"], r["shard"], r["imagem"], r["retinopatia"], r["dataset"]])
    meta = dict(
        dataset=NOVO_NOME, origem="ddr_eyepacs", split_sorteado="train", n_alvo=N_ALVO, semente=SEMENTE,
        gerador="numpy.random.default_rng(semente).choice(sem reposicao), estratos em ordem lexicografica, "
                "unidades de cada estrato em ordem alfabetica do identificador",
        unidade_de_sorteio="paciente quando ha identificador (EyePACS '<id>_left|right': os dois olhos juntos); "
                           "imagem quando nao ha (DDR e EyePACS de nome hexadecimal)",
        estratificacao="(fonte, imagens da unidade, positivos da unidade); alocacao proporcional; unidades de "
                       "1 imagem fecham 9.350 imagens e round(9.350 x prevalencia) positivos",
        ordem="registros na ordem do motor no treino original (split_files + .idx), 100 por shard",
        validacao_teste="inteiros: hard links para os arquivos val*/test* do ddr_eyepacs",
        treino_completo=contagem(imgs), subconjunto=contagem(escolhidas),
        unidades_sorteadas={
            "pacientes": len({x["unidade"] for x in escolhidas if x["unidade"].startswith("eyepacs_pac:")}),
            "imagens_de_pacientes": sum(x["unidade"].startswith("eyepacs_pac:") for x in escolhidas),
            "imagens_sem_paciente": sum(x["unidade"].startswith("imagem:") for x in escolhidas)},
        estratos=tabela, sha256_shards_treino=hashes, lista=LISTA.name,
        gerado_em=time.strftime("%Y-%m-%d %H:%M:%S"))
    META.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: meta[k] for k in ("treino_completo", "subconjunto")}, indent=1))
    for t in tabela:
        print(t)


def verifica(a):
    """Le a variante como o motor le e confere com a lista; val/teste identicos ao original."""
    orig, dest = Path(a.orig), Path(a.destino)
    lista = list(csv.DictReader(open(LISTA)))
    ent = _entries(split_files(str(dest), "train"))
    if len(ent) != len(lista):
        raise SystemExit(f"treino: {len(ent)} registros x {len(lista)} na lista")
    hand = {}
    for (f, off), x in zip(ent, lista):
        fh = hand.get(f) or hand.setdefault(f, open(f, "rb"))
        nome, y = le_exemplo(_read_record(fh, off))
        if nome != x["imagem"] or y != int(x["retinopatia"]) or os.path.basename(f) != x["shard_novo"]:
            raise SystemExit(f"{f}@{off}: ({nome},{y}) x lista ({x['imagem']},{x['retinopatia']})")
    for fh in hand.values():
        fh.close()
    print(f"[verifica] treino: {len(ent)} registros lidos pelo leitor do motor e iguais a lista")
    for sp in ("val", "test"):
        fo, fn = split_files(str(orig), sp), split_files(str(dest), sp)
        if [os.path.basename(x) for x in fo] != [os.path.basename(x) for x in fn]:
            raise SystemExit(f"{sp}: arquivos diferentes")
        for x, y in zip(fo, fn):
            for s in ("", ".idx"):
                if os.stat(x + s).st_ino != os.stat(y + s).st_ino:
                    raise SystemExit(f"{y + s} nao e hard link de {x + s}")
        if _fingerprint(fo, 0) != _fingerprint(fn, 0):
            raise SystemExit(f"{sp}: impressao digital diferente")
        print(f"[verifica] {sp}: {len(_entries(fn))} registros, {len(fn)} arquivos = hard links do ddr_eyepacs")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orig", default="/data/ddr_eyepacs")
    p.add_argument("--destino", default=f"/data/{NOVO_NOME}")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--gera", action="store_true")
    g.add_argument("--verifica", action="store_true")
    a = p.parse_args()
    gera(a) if a.gera else verifica(a)


if __name__ == "__main__":
    main()
