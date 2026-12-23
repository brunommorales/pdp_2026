"""Modelos PyTorch da bateria v2 + grupos de parametros (weight decay / layer decay)."""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

WEIGHTS = Path(os.environ.get("HCPA_WEIGHTS_DIR", "/w"))
RETFOUND_CKPT = Path(os.environ.get("HCPA_RETFOUND_CKPT",
                                    "/hcpa/retfound_green/weights/retfoundgreen_statedict.pth"))

# media/desvio na escala 0..1 (o motor divide por 255 antes)
NORM = {
    # tf_efficientnetv2_s.in1k (timm) e EfficientNetV2S (Keras) vem do MESMO
    # checkpoint oficial do TF; entrada em [-1, 1].
    "effnetv2s": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    # inception_v3.tf_in1k (timm) ~ InceptionV3 do Keras (mesma origem; dif. max ~1e-3)
    "inceptionv3": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "cvt13": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # RETFound-Green foi pre-treinado com media/desvio 0,5 (README oficial; o codigo
    # antigo do projeto ja registrava isso). A v2 usava ImageNet por engano -- corrigido
    # em 10/11/2026 apos auditoria; execucoes de RETFound anteriores sao invalidas.
    "retfound": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


class RetFoundGreen(nn.Module):
    """ViT-S/14 + 4 registradores (DINOv2) com os pesos do RETFound-Green.

    Mesma cabeca da bateria antiga (media dos tokens de patch -> Linear), agora
    com drop path e com decaimento de LR por camada aplicado pelo otimizador.
    """

    def __init__(self, img_size=392, drop_path=0.1, head_dropout=0.0, ckpt=RETFOUND_CKPT):
        super().__init__()
        import timm
        self.backbone = timm.create_model("vit_small_patch14_reg4_dinov2", pretrained=False,
                                          img_size=(img_size, img_size), num_classes=0,
                                          drop_path_rate=drop_path)
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        if isinstance(sd, dict):
            for k in ("state_dict", "model", "model_state_dict", "backbone_state_dict"):
                if isinstance(sd.get(k), dict):
                    sd = sd[k]; break
        clean = {}
        for k, v in sd.items():
            for p in ("module.", "model.", "backbone."):
                if k.startswith(p):
                    k = k[len(p):]
            clean[k] = v
        inc = self.backbone.load_state_dict(clean, strict=False)
        bad = [k for k in list(inc.missing_keys) + list(inc.unexpected_keys)
               if not k.startswith(("head.", "classifier."))]
        if bad:
            raise RuntimeError(f"[retfound] checkpoint nao encaixou: {bad[:10]}")
        self.backbone.reset_classifier(0, global_pool="avg")
        self.head_drop = nn.Dropout(head_dropout) if head_dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self.backbone.num_features, 1)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
        self.num_layers = len(self.backbone.blocks)

    def forward(self, x):
        return self.classifier(self.head_drop(self.backbone(x)))

    def layer_id(self, name: str) -> int:
        """0 = embeddings, i+1 = bloco i, L+1 = norma final e cabeca (estilo BEiT/MAE)."""
        if name.startswith("backbone."):
            name = name[len("backbone."):]
            if name.startswith(("cls_token", "reg_token", "pos_embed", "patch_embed", "mask_token")):
                return 0
            if name.startswith("blocks."):
                return int(name.split(".")[1]) + 1
        return self.num_layers + 1


def build_model(args):
    m = args.model
    if m == "effnetv2s":
        import timm
        # A receita passa drop 0.2 / drop path 0.2 = defaults do EfficientNetV2S do
        # Keras (dropout antes da cabeca e drop_connect nos blocos), para os dois
        # frameworks treinarem a MESMA rede com a MESMA regularizacao.
        model = timm.create_model("tf_efficientnetv2_s.in1k", pretrained=True, num_classes=1,
                                  drop_rate=args.head_dropout, drop_path_rate=args.drop_path)
        # O timm inicializa a cabeca da EfficientNet com U(-1, 1) (init "goog" com
        # fan_out=1), o que da logits enormes no inicio (perda ~1,9 contra ~0,69).
        # Mesma inicializacao do Keras e das outras familias: normal truncada 0,02.
        nn.init.trunc_normal_(model.classifier.weight, std=0.02)
        nn.init.zeros_(model.classifier.bias)
    elif m == "inceptionv3":
        import timm
        # Pesos portados do TF (mesma origem do Keras). Sem cabeca auxiliar (aux_logits
        # desligado no timm), entao todo parametro recebe gradiente (find_unused=False).
        # InceptionV3 nao tem stochastic depth: drop_path nao se aplica.
        if args.drop_path > 0:
            raise SystemExit("inceptionv3 nao suporta drop_path; use --drop_path 0")
        model = timm.create_model("inception_v3.tf_in1k", pretrained=True, num_classes=1,
                                  drop_rate=args.head_dropout)
        nn.init.trunc_normal_(model.fc.weight, std=0.02)
        nn.init.zeros_(model.fc.bias)
        # MESMA REDE NOS DOIS FRAMEWORKS: a InceptionV3 do Keras usa BatchNorm sem gamma
        # (scale=False); a do timm tem gamma (todos = 1 nos pesos portados). Congela o gamma
        # em 1 -> parametrizacao identica. O momentum (0,1 aqui = 0,9 na convencao Keras) e
        # igualado no motor TF.
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d) and mod.weight is not None:
                mod.weight.requires_grad_(False)
    elif m == "cvt13":
        from cvt import load_cvt13
        locs = tuple(int(x) for x in str(args.tr_locs).split(",") if x.strip()) if args.token_reduction else ()
        model = load_cvt13(str(WEIGHTS / "cvt" / "cvt-13-384-22k" / "pytorch_model.bin"),
                           drop_path_rate=args.drop_path, tr_keep=args.tr_keep, tr_locs=locs,
                           head_dropout=args.head_dropout)
    elif m == "retfound":
        model = RetFoundGreen(img_size=args.img_size, drop_path=args.drop_path,
                              head_dropout=args.head_dropout)
    else:
        raise SystemExit(f"modelo desconhecido: {m}")
    return model


def param_groups(model, weight_decay: float, layer_decay: float = 1.0):
    """Sem weight decay em vieses, normas e tokens; layer decay opcional (ViT).

    Cada grupo carrega `lr_scale`; o motor faz lr_grupo = lr(passo) * lr_scale.
    """
    no_wd_names = set()
    if hasattr(model, "no_weight_decay_names"):
        no_wd_names |= set(model.no_weight_decay_names())
    use_ld = layer_decay < 1.0 and hasattr(model, "layer_id")
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim <= 1 or n.endswith(".bias") or n in no_wd_names or \
            n.split(".")[-1] in ("cls_token", "reg_token", "pos_embed")
        if use_ld:
            lid = model.layer_id(n)
            scale = layer_decay ** (model.num_layers + 1 - lid)
        else:
            lid, scale = 0, 1.0
        key = (no_wd, lid)
        g = groups.setdefault(key, {"params": [], "weight_decay": 0.0 if no_wd else weight_decay,
                                    "lr_scale": scale, "names": []})
        g["params"].append(p)
        g["names"].append(n)
    out = []
    for g in groups.values():
        g.pop("names")
        out.append(g)
    return out
