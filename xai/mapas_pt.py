#!/usr/bin/env python3
"""Mapas de atribuicao + oclusao de UMA versao PyTorch treinada pelo motor v2.

  python3 /v2/xai/mapas_pt.py --abordagem hybrid_opt --pesos /v2/xai/pesos/hybrid_opt_gh200.pt \
      --saida /v2/xai/saida/mapas_hybrid_opt_gh200.npz [--max_olhos 3] [--sem_pesos]

O modelo e montado pelo proprio motor (models_pt.build_model) com os argumentos da receita
da bateria (v2/approaches/<abordagem>.env) e avaliado em FP32 eager com os pesos mestres
salvos no treino (HCPA_WEIGHTS_OUT), inclusive nas versoes BF16/compiladas.

Atribuicao no ponto mais proximo da decisao:
  inceptionv3  Grad-CAM na saida do Mixed_7c (8x8)
  cvt13        Grad-CAM nos tokens que ENTRAM no ultimo bloco do estagio 3 (19x19): a cabeca
               usa so o CLS desse bloco, que le esses tokens; com reducao de tokens a atencao
               segue lendo a grade inteira (k/v por convolucao), entao serve as duas versoes
  retfound     Grad-CAM nos tokens de patch do ultimo bloco (28x28) e atencao RECEBIDA
               propagada (rollout); a cabeca usa a media dos patches, nao o CLS
Oclusao (comum.py): p(original), p(lesoes apagadas), p(controle de mesma area), em EVAL px.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/v2/engine")
import comum as C                                           # noqa: E402
from common import build_parser                             # noqa: E402
from models_pt import build_model                           # noqa: E402


def monta(abordagem: str, pesos: str | None, dev):
    a = build_parser("pt").parse_args(["--approach", abordagem, "--data_dir", "-", "--results_dir", "-"]
                                      + C.args_da_abordagem(abordagem))
    m = build_model(a)
    epoca = -1
    if pesos:
        ck = torch.load(pesos, map_location="cpu", weights_only=True)
        sd = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in ck["state_dict"].items()}
        m.load_state_dict(sd)
        epoca = int(ck.get("epoch", -1))
    return m.float().eval().to(dev), a, epoca


class Gancho:
    """Guarda a saida de um modulo e o gradiente dela."""

    def __init__(self, mod):
        self.act = self.grad = None
        self.h = mod.register_forward_hook(self._f)

    def _f(self, _m, _i, out):
        self.act = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grad", g))


def gradcam_espacial(act, grad):              # [1,C,H,W] -> HxW
    w = grad.mean(dim=(2, 3), keepdim=True)
    return torch.relu((w * act).sum(1))[0]


def gradcam_tokens(act, grad, prefixo: int):  # [1,N,D] -> g x g
    c = (act * grad).sum(-1)[0][prefixo:]
    g = int(round(c.numel() ** 0.5))
    return torch.relu(c[:g * g]).reshape(g, g)


def rollout_recebida(backbone, x):
    """Atencao recebida propagada (identidade/2 + atencao/2, normalizada por linha)."""
    cap = {}
    hs = [b.attn.qkv.register_forward_hook(lambda _m, _i, o, i=i: cap.__setitem__(i, o.detach()))
          for i, b in enumerate(backbone.blocks)]
    with torch.no_grad():
        backbone(x)
    for h in hs:
        h.remove()
    R = None
    for i, b in enumerate(backbone.blocks):
        at = b.attn
        qkv = cap[i]
        n = qkv.shape[1]
        qkv = qkv.reshape(1, n, 3, at.num_heads, at.head_dim).permute(2, 0, 3, 1, 4)
        q, k = at.q_norm(qkv[0]), at.k_norm(qkv[1])
        a = ((q @ k.transpose(-2, -1)) * at.scale).softmax(-1).mean(1)[0]       # [N,N]
        a = 0.5 * a + 0.5 * torch.eye(n, device=a.device)
        a = a / a.sum(-1, keepdim=True)
        R = a if R is None else a @ R
    imp = R.mean(0)[backbone.num_prefix_tokens:]
    g = int(round(imp.numel() ** 0.5))
    return imp[:g * g].reshape(g, g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abordagem", required=True)
    ap.add_argument("--pesos", default="")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--max_olhos", type=int, default=0)
    ap.add_argument("--sem_pesos", action="store_true", help="teste: pesos pre-treinados, sem treino")
    a = ap.parse_args()
    if not a.sem_pesos and not a.pesos:
        raise SystemExit("--pesos obrigatorio (ou --sem_pesos para teste)")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False          # mapas em FP32 de verdade
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    model, args, epoca = monta(a.abordagem, None if a.sem_pesos else a.pesos, dev)
    lado, nome = args.img_size, args.model

    if nome == "inceptionv3":
        alvo, prefixo = model.Mixed_7c, None
    elif nome == "cvt13":
        # a decisao sai SO do CLS do ultimo bloco, que le os tokens que entram nele: a
        # saida de patches do ultimo bloco nao chega ao logit (gradiente zero). Atribui-se
        # entao na saida do PENULTIMO bloco = entrada do ultimo.
        alvo, prefixo = model.stages[-1].layers[-2], 1
    elif nome == "retfound":
        alvo, prefixo = model.backbone.blocks[-1], model.backbone.num_prefix_tokens
    else:
        raise SystemExit(f"modelo sem atribuicao definida: {nome}")
    gancho = Gancho(alvo)

    def tensor(raw):
        return torch.from_numpy(C.normaliza(raw, nome)).permute(2, 0, 1).unsqueeze(0).to(dev)

    def prob(raw):
        with torch.no_grad():
            return float(torch.sigmoid(model(tensor(raw)).reshape(-1)[0]))

    stems = C.olhos()
    if a.max_olhos:
        stems = stems[:a.max_olhos]
    gc, ro, p, p0, ples, pctr = [], [], [], [], [], []
    for i, s in enumerate(stems):
        raw = C.imagem(s, lado)
        x = tensor(raw).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logit = model(x).reshape(-1)[0]
        logit.backward()
        cam = gradcam_espacial(gancho.act, gancho.grad) if prefixo is None else \
            gradcam_tokens(gancho.act, gancho.grad, prefixo)
        gc.append(cam.detach().float().cpu().numpy())
        p.append(float(torch.sigmoid(logit.detach())))
        if nome == "retfound":
            ro.append(rollout_recebida(model.backbone, tensor(raw)).float().cpu().numpy())
        # oclusao na resolucao comum (mesmas regioes para todos os modelos)
        r512 = C.imagem(s, C.EVAL)
        les, ctr = C.regioes_oclusao(s)
        p0.append(prob(C.redimensiona(r512, lado)))
        ples.append(prob(C.redimensiona(C.apaga(r512, les), lado)))
        pctr.append(float(np.mean([prob(C.redimensiona(C.apaga(r512, c), lado)) for c in ctr]))
                    if ctr else float("nan"))
        if i % 25 == 0:
            print(f"[mapas] {a.abordagem} {i + 1}/{len(stems)} p={p[-1]:.3f} "
                  f"p0={p0[-1]:.3f} p_les={ples[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    campos = dict(stems=np.array(stems), p=np.array(p), p0=np.array(p0), p_les=np.array(ples),
                  p_ctr=np.array(pctr), gradcam=np.stack(gc), abordagem=a.abordagem, modelo=nome,
                  lado=lado, epoca=epoca, framework="pt", pesos=a.pesos or "sem_pesos")
    if ro:
        campos["rollout"] = np.stack(ro)
    C.salva(Path(a.saida), **campos)
    print(f"[ok] {a.abordagem}: {len(stems)} olhos, grade {gc[0].shape}, epoca {epoca}, "
          f"{time.time() - t0:.0f}s -> {a.saida}")


if __name__ == "__main__":
    main()
