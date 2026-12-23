"""Explicabilidade v2 -- partes comuns (PT e TF usam este modulo; sem torch nem TF aqui).

Olhos avaliados: DDR do subconjunto de segmentacao de lesoes (mascaras de especialistas:
EX exsudato duro, HE hemorragia, MA microaneurisma, SE exsudato mole) que estao no TESTE do
nosso ddr_eyepacs (provenance.csv) e sao positivos -- o modelo nunca treinou neles. Mesmo
recorte da analise antiga (explain/lesion.py), agora com os modelos da bateria v2.

Pre-processamento = o do motor (data_cache.py): JPG -> RGB -> resize BILINEAR (PIL) para o
lado do modelo; normalizacao (x/255 - media)/desvio do modelo (models_pt.NORM).
"""
from __future__ import annotations

import csv
import glob
import hashlib
import os
import shlex
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(os.environ.get("HCPA_PROJECT", "/hcpa"))       # incontainer: projeto so-leitura
V2 = Path(os.environ.get("HCPA_V2", "/v2"))
SEG = PROJ / "data" / "ddr_lesionseg" / "lesion_segmentation"
PROV = PROJ / "data" / "ddr_eyepacs" / "provenance.csv"
TIPOS = ("EX", "HE", "MA", "SE")
EVAL = 512          # resolucao comum de avaliacao (mascaras, oclusao, metricas)
G = 16              # grade comum das metricas de cobertura (justa entre resolucoes nativas)
ORCAMENTOS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)

# media/desvio na escala 0..1 -- copia de models_pt.NORM (o TF usa os mesmos valores)
NORM = {"inceptionv3": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "cvt13": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        "retfound": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}


def args_da_abordagem(abordagem: str) -> list[str]:
    """ENGINE_ARGS da receita da bateria (v2/approaches/*.env), como o run_v2.srm monta."""
    cmd = (f"source {V2}/approaches/_common.env; source {V2}/approaches/{abordagem}.env; "
           "printf '%s\\n' \"${ENGINE_ARGS[@]}\"")
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True).stdout
    return [t for t in out.splitlines() if t]


def framework_da_abordagem(abordagem: str) -> str:
    out = subprocess.run(["bash", "-c", f"source {V2}/approaches/_common.env; "
                          f"source {V2}/approaches/{abordagem}.env; echo $FRAMEWORK"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return out


def olhos() -> list[str]:
    """Positivos do teste do ddr_eyepacs (fonte DDR) com mascara de lesao, ordenados."""
    masks = glob.glob(str(SEG / "annotations" / "*" / "*" / "*.tif"))
    com_mascara = {os.path.splitext(os.path.basename(m))[0] for m in masks}
    out = []
    for x in csv.DictReader(open(PROV)):
        if x["split"] == "test" and x["dataset"].lower() == "ddr" and x["retinopatia"] == "1":
            s = os.path.splitext(x["imagem"])[0]
            if s in com_mascara:
                out.append(s)
    return sorted(set(out))


def _um(padrao: str):
    h = glob.glob(padrao)
    return h[0] if h else None


def imagem(stem: str, lado: int) -> np.ndarray:
    """RGB uint8 (lado, lado, 3), resize BILINEAR como o motor."""
    p = _um(str(SEG / "images" / "*" / f"{stem}.jpg"))
    if p is None:
        raise FileNotFoundError(stem)
    return np.asarray(Image.open(p).convert("RGB").resize((lado, lado), Image.BILINEAR), np.uint8)


def redimensiona(raw: np.ndarray, lado: int) -> np.ndarray:
    if raw.shape[0] == lado:
        return raw
    return np.asarray(Image.fromarray(raw).resize((lado, lado), Image.BILINEAR), np.uint8)


def normaliza(raw: np.ndarray, modelo: str) -> np.ndarray:
    """HWC uint8 -> HWC float32 normalizado como no treino."""
    m, s = NORM[modelo]
    return ((raw.astype(np.float32) / 255.0 - np.array(m, np.float32)) / np.array(s, np.float32))


def mascaras(stem: str, lado: int = EVAL):
    """(uniao bool, {tipo: bool}) no lado pedido; resize NEAREST (mesmo resize da imagem)."""
    uni = np.zeros((lado, lado), bool)
    por = {}
    for t in TIPOS:
        p = _um(str(SEG / "annotations" / "*" / t / f"{stem}.tif"))
        if p is None:
            por[t] = np.zeros((lado, lado), bool)
            continue
        m = np.asarray(Image.open(p).convert("L").resize((lado, lado), Image.NEAREST)) > 0
        por[t] = m
        uni |= m
    return uni, por


def retina(raw: np.ndarray) -> np.ndarray:
    return raw.mean(2) > 12


def para_grade(x: np.ndarray, reduz="mean") -> np.ndarray:
    s = x.shape[0] // G
    v = x[:G * s, :G * s].reshape(G, s, G, s)
    return v.mean(axis=(1, 3)) if reduz == "mean" else v.max(axis=(1, 3))


def amplia(mapa: np.ndarray, lado: int = EVAL) -> np.ndarray:
    """Mapa nativo (g x g, qualquer escala) -> lado x lado [0,1], bilinear."""
    m = mapa.astype(np.float32)
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    im = Image.fromarray(m, mode="F").resize((lado, lado), Image.BILINEAR)
    return np.asarray(im, np.float32)


# ------------------------------------------------------------------ oclusao --
def _rng(stem: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha1(stem.encode()).hexdigest()[:8], 16))


def regioes_oclusao(stem: str):
    """Em EVAL: (lesoes dilatadas, [ate 2 regioes-controle de mesma area]).

    Controle = a mascara de lesao transladada para dentro da retina, quase sem tocar lesao.
    Sorteio com semente fixa POR OLHO: o mesmo controle para todos os modelos (pareado);
    a analise antiga sorteava por modelo e sem semente.
    """
    import cv2
    raw = imagem(stem, EVAL)
    uni, _ = mascaras(stem, EVAL)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dil = lambda m: cv2.dilate(m.astype(np.uint8), ker).astype(bool)   # noqa: E731
    ret = retina(raw)
    rng = _rng(stem)
    area, ctr = uni.sum(), []
    for _ in range(60):
        dy, dx = (int(v) for v in rng.integers(-int(.3 * EVAL), int(.3 * EVAL), 2))
        sh = np.roll(np.roll(uni, dy, 0), dx, 1) & ret
        if sh.sum() >= 0.7 * area and (sh & uni).sum() <= 0.1 * max(1, sh.sum()):
            ctr.append(dil(sh))
            if len(ctr) == 2:
                break
    return dil(uni), ctr


def apaga(raw512: np.ndarray, regiao: np.ndarray) -> np.ndarray:
    """Inpainting Telea (raio 4) em EVAL, como na analise antiga."""
    import cv2
    return cv2.inpaint(raw512, regiao.astype(np.uint8) * 255, 4, cv2.INPAINT_TELEA)


def salva(caminho: Path, **campos):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(caminho, **campos)


def descricao_cmd(argv) -> str:
    return " ".join(shlex.quote(a) for a in argv)
