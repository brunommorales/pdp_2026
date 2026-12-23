"""Cache de imagens decodificadas, IDENTICO nos dois frameworks.

Antes: o PT base relia e decodificava o JPEG do disco a cada epoca, o TF
decodificava na 1a epoca (dentro do cronometro), o PyTorch antes dele, e cada
framework redimensionava com uma biblioteca diferente. Agora:

  1. o rank local 0 de cada no decodifica TODOS os splits UMA vez, com o mesmo
     codigo (protobuf do pacote `tfrecord` + PIL), para um arquivo uint8
     [N, S, S, 3] no disco local do no (memmap);
  2. os outros ranks do no esperam o marcador `.done`;
  3. o tempo de decodificacao e registrado a parte e fica FORA do tempo de
     treino nos dois frameworks.

O aumento de dados acontece depois, na GPU, com a mesma definicao nos dois.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import queue
import struct
import threading
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

SPLIT_GLOBS = {"train": ["train*.tfrec"], "val": ["val*.tfrec", "valid*.tfrec"], "test": ["test*.tfrec"]}


def split_files(data_dir: str, split: str):
    files = []
    for g in SPLIT_GLOBS[split]:
        files += sorted(glob.glob(os.path.join(data_dir, g)))
    # 'val*' ja casa 'valid*'; remove duplicatas preservando a ordem
    seen, out = set(), []
    for f in files:
        if f not in seen:
            seen.add(f); out.append(f)
    return out


def _entries(files):
    ent = []
    for f in files:
        idx = f + ".idx"
        if not os.path.exists(idx):
            raise FileNotFoundError(f"indice ausente: {idx}")
        offs = np.loadtxt(idx, dtype=np.int64, usecols=0, ndmin=1)
        ent += [(f, int(o)) for o in np.atleast_1d(offs)]
    return ent


def _read_record(fh, offset):
    fh.seek(offset)
    n = struct.unpack("<Q", fh.read(8))[0]
    fh.read(4)
    data = fh.read(n)
    return data


def _decode_chunk(args):
    """Worker: decodifica entries[i0:i1] direto no memmap (sem devolver arrays)."""
    entries, i0, out_path, size = args
    from PIL import Image
    from tfrecord import example_pb2
    arr = np.load(out_path, mmap_mode="r+")
    labels, names = [], []
    handles = {}
    try:
        for k, (f, off) in enumerate(entries):
            fh = handles.get(f)
            if fh is None:
                fh = handles[f] = open(f, "rb")
            ex = example_pb2.Example()
            ex.ParseFromString(_read_record(fh, off))
            feats = ex.features.feature
            img = Image.open(io.BytesIO(feats["imagem"].bytes_list.value[0])).convert("RGB")
            if img.size != (size, size):
                img = img.resize((size, size), Image.BILINEAR)
            arr[i0 + k] = np.asarray(img, dtype=np.uint8)
            labels.append(int(feats["retinopatia"].int64_list.value[0]))
            if "image_name" in feats:
                names.append(feats["image_name"].bytes_list.value[0].decode("utf-8", "replace"))
            else:
                names.append(f"{os.path.basename(f)}@{off}")
    finally:
        for fh in handles.values():
            fh.close()
        arr.flush()
        del arr
    return i0, labels, names


def _fingerprint(files, size):
    h = hashlib.sha1()
    for f in files:
        st = os.stat(f)
        h.update(f"{os.path.basename(f)}:{st.st_size}".encode())
    h.update(f"size={size}".encode())
    return h.hexdigest()[:16]


def cache_paths(cache_dir, dataset, split, size):
    base = Path(cache_dir) / f"{dataset}_{split}_{size}"
    return dict(img=base.with_suffix(".u8.npy"), lab=base.with_suffix(".labels.npy"),
                names=base.with_suffix(".names.json"), done=base.with_suffix(".done"))


def build_split(data_dir, dataset, split, size, cache_dir, nproc=None, log=print):
    files = split_files(data_dir, split)
    if not files:
        raise SystemExit(f"[cache] nenhum TFRecord de {split} em {data_dir}")
    fp = _fingerprint(files, size)
    P = cache_paths(cache_dir, dataset, split, size)
    if P["done"].exists() and P["done"].read_text().strip() == fp:
        return 0.0
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ent = _entries(files)
    n = len(ent)
    arr = np.lib.format.open_memmap(P["img"], mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    del arr
    nproc = nproc or max(1, min(32, (os.cpu_count() or 4)))
    chunk = int(np.ceil(n / (nproc * 4)))
    jobs = [(ent[i:i + chunk], i, str(P["img"]), size) for i in range(0, n, chunk)]
    labels = np.zeros(n, dtype=np.float32)
    names = [""] * n
    with get_context("fork").Pool(nproc) as pool:
        for i0, lab, nm in pool.imap_unordered(_decode_chunk, jobs):
            labels[i0:i0 + len(lab)] = lab
            names[i0:i0 + len(nm)] = nm
    np.save(P["lab"], labels)
    with open(P["names"], "w") as fh:
        json.dump(names, fh)
    P["done"].write_text(fp)
    dt = time.time() - t0
    log(f"[cache] {split}: {n} imagens {size}px decodificadas em {dt:.1f}s ({nproc} procs) -> {P['img']}")
    return dt


def wait_split(dataset, split, size, cache_dir, timeout=3600):
    P = cache_paths(cache_dir, dataset, split, size)
    t0 = time.time()
    while not P["done"].exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(f"[cache] esperei {timeout}s por {P['done']}")
        time.sleep(1.0)


def load_split(dataset, split, size, cache_dir):
    P = cache_paths(cache_dir, dataset, split, size)
    imgs = np.load(P["img"], mmap_mode="r")
    labels = np.load(P["lab"])
    with open(P["names"]) as fh:
        names = json.load(fh)
    return imgs, labels, names


def prepare_all(data_dir, dataset, size, cache_dir, local_rank, log=print):
    """Rank local 0 decodifica; os outros esperam. Retorna o tempo de decodificacao.

    A decodificacao roda num SUBPROCESSO limpo (python -m data_cache): o processo
    de treino ja tem CUDA/TF iniciados e threads vivas, e fork nesse estado pode
    travar; spawn reimportaria o script de treino (e o TF) em cada filho.
    """
    import subprocess
    import sys
    t0 = time.time()
    if local_rank == 0:
        cmd = [sys.executable, os.path.abspath(__file__), "--data_dir", data_dir, "--dataset", dataset,
               "--size", str(size), "--cache_dir", str(cache_dir)]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for ln in r.stdout.splitlines():
            log(ln)
        if r.returncode != 0:
            raise SystemExit(f"[cache] decodificacao falhou (exit {r.returncode})")
    else:
        for sp in ("train", "val", "test"):
            wait_split(dataset, sp, size, cache_dir)
    return time.time() - t0


def _cli():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--nproc", type=int, default=0)
    a = ap.parse_args()
    for sp in ("train", "val", "test"):
        build_split(a.data_dir, a.dataset, sp, a.size, a.cache_dir, nproc=a.nproc or None,
                    log=lambda *x: print(*x, flush=True))


# --------------------------------------------------------------- produtor ----
class BatchProducer:
    """Thread que monta lotes uint8 (np.take do memmap) a frente da GPU.

    Mesmo produtor nos dois frameworks. `alloc(i)` devolve o buffer de destino
    do slot i como (imagens, rotulos) (no PyTorch: memoria pinned); `wait_slot(i)`
    bloqueia ate o consumidor liberar o slot (no PyTorch: evento CUDA da copia
    H2D). Sem `alloc`, cada lote e um array novo (caminho do TensorFlow).
    """

    _END = object()

    def __init__(self, images, labels, batches, depth=4, alloc=None, wait_slot=None):
        self.images, self.labels = images, labels
        self.batches = batches          # iteravel de arrays de indices [B]
        self.depth = depth
        self.nslots = depth + 2       # fila cheia + 1 sendo escrito + 1 em uso
        self.q = queue.Queue(maxsize=depth)
        self.alloc = alloc
        self.wait_slot = wait_slot
        self.err = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            slot = 0
            for idx in self.batches:
                if self.alloc is not None:
                    if self.wait_slot is not None:
                        self.wait_slot(slot)
                    xb, yb = self.alloc(slot, len(idx))
                    np.take(self.images, idx, axis=0, out=xb)
                    np.take(self.labels, idx, axis=0, out=yb)
                else:
                    xb = np.take(self.images, idx, axis=0)
                    yb = self.labels[idx].astype(np.float32)
                self.q.put((slot, xb, yb))
                slot = (slot + 1) % self.nslots
        except BaseException as exc:   # repassa ao consumidor
            self.err = exc
        finally:
            self.q.put(self._END)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is self._END:
                if self.err is not None:
                    raise self.err
                return
            yield item


if __name__ == "__main__":
    _cli()
