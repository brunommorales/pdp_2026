"""CvT-13 (Wu et al., ICCV 2021) em PyTorch puro, com nomes de parametros iguais
aos do `transformers` (CvtForImageClassification), para carregar o checkpoint
pre-treinado do HuggingFace sem depender da biblioteca.

O CvT ja e um hibrido CNN+Transformer: o embedding de tokens e convolucional
(conv 7x7/3x3 com stride) e as projecoes Q/K/V de cada bloco sao convolucoes
depthwise 3x3 + BatchNorm (K/V com stride 2). Por isso NAO tem positional
embedding, e roda em qualquer resolucao (aqui 299 px -> grades 75, 38 e 19).

Diferencas deliberadas em relacao ao `transformers` (nenhuma muda os pesos):
  * atencao via F.scaled_dot_product_attention (mesma conta; escala embed_dim^-0.5
    como no CvT original);
  * drop path so no ramo residual (o HF aplica no estado inteiro apos a soma) e
    taxas lineares por bloco (o HF indexa a lista pelo estagio).

REDUCAO DE TOKENS (estagio 3, que concentra ~2/3 dos FLOPs)
-----------------------------------------------------------
O defeito (b) da bateria antiga era um top-k sobre uma projecao linear: o top-k
nao propaga gradiente, entao o "seletor" nunca treinava. Aqui:

  * pontuador estilo DynamicViT (Rao et al., NeurIPS 2021): LN -> MLP com
    contexto local + global -> 1 logit por token;
  * selecao Gumbel-top-k no treino (amostragem sem reposicao proporcional a
    softmax(logit); Kool et al., 2019) e top-k deterministico na avaliacao;
  * estimador straight-through: os tokens mantidos sao multiplicados por
    sigma(z)/sg(sigma(z)) -- vale 1 na ida, mas leva gradiente ao pontuador
    na volta. O teste exigido (gradiente nao nulo no pontuador) passa.

Como o CvT projeta Q/K/V com convolucao sobre a GRADE 2D, nao da para remover
tokens da sequencia. A poda preserva a estrutura (como a extensao de DynamicViT
para modelos hierarquicos, Rao et al., TPAMI 2023, e o Evo-ViT): a grade
completa e mantida; tokens podados ficam congelados (identidade) e continuam
servindo de contexto K/V; so os ativos passam pela projecao Q, pela atencao,
pela projecao de saida e pelo MLP -- que sao o grosso do custo. A economia
acontece no TREINO (forward e backward), que e o que o estudo mede.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CVT13 = dict(embed_dim=(64, 192, 384), depth=(1, 2, 10), num_heads=(1, 3, 6),
             patch_sizes=(7, 3, 3), patch_stride=(4, 2, 2), patch_padding=(2, 1, 1),
             kernel_qkv=3, padding_q=1, padding_kv=1, stride_q=1, stride_kv=2,
             mlp_ratio=4.0, cls_token=(False, False, True))


def drop_path(x, p: float, training: bool):
    if p <= 0.0 or not training:
        return x
    keep = 1.0 - p
    mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)
    return x * mask / keep


# ---------------------------------------------------------------- blocos -----
class _ConvEmbed(nn.Module):           # CvtConvEmbeddings
    def __init__(self, k, cin, dim, stride, pad):
        super().__init__()
        self.projection = nn.Conv2d(cin, dim, kernel_size=k, stride=stride, padding=pad)
        self.normalization = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.projection(x)
        b, c, h, w = x.shape
        x = self.normalization(x.flatten(2).transpose(1, 2))
        return x, h, w                  # (B, HW, C)


class _Embeddings(nn.Module):           # CvtEmbeddings
    def __init__(self, k, cin, dim, stride, pad):
        super().__init__()
        self.convolution_embeddings = _ConvEmbed(k, cin, dim, stride, pad)

    def forward(self, x):
        return self.convolution_embeddings(x)


class _ConvProjInner(nn.Module):        # CvtSelfAttentionConvProjection
    def __init__(self, dim, k, pad, stride):
        super().__init__()
        self.convolution = nn.Conv2d(dim, dim, k, stride=stride, padding=pad, bias=False, groups=dim)
        self.normalization = nn.BatchNorm2d(dim)

    def forward(self, x2d):
        return self.normalization(self.convolution(x2d))


class _ConvProj(nn.Module):             # CvtSelfAttentionProjection (dw_bn + linear rearrange)
    def __init__(self, dim, k, pad, stride):
        super().__init__()
        self.convolution_projection = _ConvProjInner(dim, k, pad, stride)

    def forward(self, x2d):
        return self.convolution_projection(x2d).flatten(2).transpose(1, 2)


class _SelfAttention(nn.Module):        # CvtSelfAttention
    def __init__(self, dim, heads, k, pad_q, pad_kv, stride_q, stride_kv, attn_drop=0.0):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.scale = dim ** -0.5        # como no CvT original (nao head_dim)
        self.attn_drop = attn_drop
        self.convolution_projection_query = _ConvProj(dim, k, pad_q, stride_q)
        self.convolution_projection_key = _ConvProj(dim, k, pad_kv, stride_kv)
        self.convolution_projection_value = _ConvProj(dim, k, pad_kv, stride_kv)
        self.projection_query = nn.Linear(dim, dim)
        self.projection_key = nn.Linear(dim, dim)
        self.projection_value = nn.Linear(dim, dim)

    def _heads(self, t):
        b, n, _ = t.shape
        return t.view(b, n, self.heads, self.dim // self.heads).transpose(1, 2)

    def forward(self, x2d, cls=None, q_index=None):
        q = self.convolution_projection_query(x2d)
        if q_index is not None:          # so as posicoes ativas viram consultas
            q = torch.gather(q, 1, q_index.unsqueeze(-1).expand(-1, -1, q.shape[-1]))
        k = self.convolution_projection_key(x2d)
        v = self.convolution_projection_value(x2d)
        if cls is not None:
            q = torch.cat((cls, q), 1); k = torch.cat((cls, k), 1); v = torch.cat((cls, v), 1)
        q = self._heads(self.projection_query(q))
        k = self._heads(self.projection_key(k))
        v = self._heads(self.projection_value(v))
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0,
                                           scale=self.scale)
        b, h, n, d = o.shape
        return o.transpose(1, 2).reshape(b, n, h * d)


class _Dense(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.dense = nn.Linear(din, dout)

    def forward(self, x):
        return self.dense(x)


class _Attention(nn.Module):            # CvtAttention
    def __init__(self, dim, heads, **kw):
        super().__init__()
        self.attention = _SelfAttention(dim, heads, **kw)
        self.output = _Dense(dim, dim)

    def forward(self, x2d, cls=None, q_index=None):
        return self.output(self.attention(x2d, cls, q_index))


class _Layer(nn.Module):                # CvtLayer
    def __init__(self, dim, heads, mlp_ratio, dpr, with_cls, **kw):
        super().__init__()
        self.with_cls = with_cls
        self.dpr = dpr
        self.attention = _Attention(dim, heads, **kw)
        self.intermediate = _Dense(dim, int(dim * mlp_ratio))
        self.output = _Dense(int(dim * mlp_ratio), dim)
        self.layernorm_before = nn.LayerNorm(dim)
        self.layernorm_after = nn.LayerNorm(dim)

    def _mlp(self, x):
        return self.output(F.gelu(self.intermediate(self.layernorm_after(x))))

    def forward(self, x, h, w, active=None):
        """x: (B, [1+]HW, C). active: (B, k) posicoes ativas na grade, ou None."""
        b, _, c = x.shape
        xn = self.layernorm_before(x)
        if self.with_cls:
            cls_n, pat_n = xn[:, :1], xn[:, 1:]
        else:
            cls_n, pat_n = None, xn
        x2d = pat_n.transpose(1, 2).reshape(b, c, h, w)
        att = self.attention(x2d, cls_n, q_index=active)
        if active is None:
            x = x + drop_path(att, self.dpr, self.training)
            return x + drop_path(self._mlp(x), self.dpr, self.training)
        # caminho podado: residual so nas posicoes ativas (+cls); o resto congela
        pat = x[:, 1:]
        gidx = active.unsqueeze(-1).expand(-1, -1, c)
        sel = torch.cat((x[:, :1], torch.gather(pat, 1, gidx)), 1)
        sel = sel + drop_path(att, self.dpr, self.training)
        sel = sel + drop_path(self._mlp(sel), self.dpr, self.training)
        pat = pat.scatter(1, gidx, sel[:, 1:])
        return torch.cat((sel[:, :1], pat), 1)


class TokenScorer(nn.Module):
    """Pontuador estilo DynamicViT: contexto local + media global dos ativos."""

    def __init__(self, dim):
        super().__init__()
        self.in_conv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
        self.out_conv = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(),
                                      nn.Linear(dim // 2, dim // 4), nn.GELU(),
                                      nn.Linear(dim // 4, 1))

    def forward(self, x):                # (B, k, C) -> (B, k)
        h = self.in_conv(x)
        c = h.shape[-1] // 2
        loc, glob = h[..., :c], h[..., c:].mean(1, keepdim=True).expand(-1, h.shape[1], -1)
        return self.out_conv(torch.cat((loc, glob), -1)).squeeze(-1)


class _Stage(nn.Module):                # CvtStage
    def __init__(self, i, cfg, dpr_list, cin):
        super().__init__()
        dim = cfg["embed_dim"][i]
        self.with_cls = cfg["cls_token"][i]
        if self.with_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.embedding = _Embeddings(cfg["patch_sizes"][i], cin, dim, cfg["patch_stride"][i],
                                     cfg["patch_padding"][i])
        self.layers = nn.ModuleList([
            _Layer(dim, cfg["num_heads"][i], cfg["mlp_ratio"], dpr_list[j], self.with_cls,
                   k=cfg["kernel_qkv"], pad_q=cfg["padding_q"], pad_kv=cfg["padding_kv"],
                   stride_q=cfg["stride_q"], stride_kv=cfg["stride_kv"])
            for j in range(cfg["depth"][i])])


class CvT(nn.Module):
    """Backbone CvT + cabeca binaria. `tr_locs` vazio => sem reducao de tokens."""

    def __init__(self, cfg=CVT13, drop_path_rate=0.1, tr_keep=0.7, tr_locs=(), head_dropout=0.0):
        super().__init__()
        self.cfg = cfg
        total = sum(cfg["depth"])
        dprs = torch.linspace(0, drop_path_rate, total).tolist()
        stages, cin, o = [], 3, 0
        for i in range(len(cfg["depth"])):
            stages.append(_Stage(i, cfg, dprs[o:o + cfg["depth"][i]], cin))
            o += cfg["depth"][i]
            cin = cfg["embed_dim"][i]
        self.stages = nn.ModuleList(stages)
        dim = cfg["embed_dim"][-1]
        self.layernorm = nn.LayerNorm(dim)
        self.head_drop = nn.Dropout(head_dropout) if head_dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(dim, 1)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
        self.tr_keep = float(tr_keep)
        self.tr_locs = tuple(int(i) for i in tr_locs)
        self.scorers = nn.ModuleDict({str(i): TokenScorer(dim) for i in self.tr_locs})
        self._debug = False            # so para testes: guarda os logits do pontuador
        self._dbg_z = []

    Z_MAX = 5.0

    def keep_schedule(self, n_tokens: int):
        """Tokens ativos por bloco do estagio 3 (para registro e calculo de FLOPs)."""
        out, k = [], n_tokens
        for li in range(self.cfg["depth"][-1]):
            if li in self.tr_locs:
                k = max(1, int(round(self.tr_keep * k)))
            out.append(k)
        return out

    # ---- reducao de tokens
    def _prune(self, loc, x, active):
        """Escolhe o novo subconjunto ativo (subconjunto do atual) e aplica o STE."""
        b, _, c = x.shape
        pat = x[:, 1:]
        cur = torch.gather(pat, 1, active.unsqueeze(-1).expand(-1, -1, c))
        # ENTRADA DESTACADA + LOGITS LIMITADOS. Sem o detach, o gradiente do
        # caminho straight-through (proporcional a <x, dL/dx>, sem limite) voltava
        # pelo pontuador para dentro do backbone e passava a dominar a direcao da
        # atualizacao: no teste de 200 epocas a norma do gradiente foi de ~4 para
        # ~1e5 a partir da epoca 16 e o modelo colapsou (AUC de validacao 0,97 ->
        # 0,85), enquanto o mesmo modelo sem poda treinou normalmente. Agora o
        # pontuador aprende pela tarefa (STE) mas nao injeta gradiente no backbone,
        # e tanh limita os logits a +-Z_MAX para nao derivarem.
        z = self.scorers[str(loc)](cur.detach()).float()            # (B, k_cur)
        z = self.Z_MAX * torch.tanh(z / self.Z_MAX)
        if self._debug:
            self._dbg_z.append(z)
        k_new = max(1, int(round(self.tr_keep * active.shape[1])))
        if self.training:   # Gumbel-top-k: explora no inicio, deterministico com o tempo
            g = -torch.log(-torch.log(torch.rand_like(z).clamp_(1e-6, 1 - 1e-6)))
            pick = torch.topk(z + g, k_new, dim=1).indices
        else:
            pick = torch.topk(z, k_new, dim=1).indices
        pick, _ = torch.sort(pick, dim=1)
        new_active = torch.gather(active, 1, pick)
        if not self.training:
            return x, new_active
        # Portao straight-through: vale 1 na ida e da ao pontuador o gradiente de
        # sigma(z)/sg(sigma(z)), isto e (1 - sigma(z)). Escrito em log-espaco: a forma
        # direta s/s.detach() vira 0/0 = NaN quando o pontuador deriva para logits
        # muito negativos (sigma(z) estoura para 0 em FP32) -- aconteceu na varredura
        # de LR, epoca 14. logsigmoid e estavel em todo o dominio.
        ls = F.logsigmoid(torch.gather(z, 1, pick))
        gate = torch.exp(ls - ls.detach()).to(x.dtype).unsqueeze(-1)
        gidx = new_active.unsqueeze(-1).expand(-1, -1, c)
        pat = pat.scatter(1, gidx, torch.gather(pat, 1, gidx) * gate)
        return torch.cat((x[:, :1], pat), 1), new_active

    def forward(self, px):
        x = px
        h = w = 0
        for si, st in enumerate(self.stages):
            x, h, w = st.embedding(x)
            b = x.shape[0]
            if st.with_cls:
                x = torch.cat((st.cls_token.expand(b, -1, -1), x), 1)
            active = None
            last = si == len(self.stages) - 1
            for li, layer in enumerate(st.layers):
                if last and li in self.tr_locs:
                    if active is None:
                        active = torch.arange(h * w, device=x.device).unsqueeze(0).expand(b, -1)
                    x, active = self._prune(li, x, active)
                x = layer(x, h, w, active)
            if last:
                cls = x[:, 0]
            else:
                x = x.transpose(1, 2).reshape(b, -1, h, w)
        return self.classifier(self.head_drop(self.layernorm(cls)))

    def no_weight_decay_names(self):
        return {n for n, _ in self.named_parameters() if n.endswith("cls_token")}


def _map_hf_key(k: str):
    """cvt.encoder.stages.i.* -> stages.i.* ; layernorm/classifier na raiz."""
    if k.startswith("cvt.encoder."):
        k = k[len("cvt.encoder."):]
    k = k.replace(".embedding.convolution_embeddings.", ".embedding.convolution_embeddings.")
    return k


def load_cvt13(path_bin: str, drop_path_rate=0.1, tr_keep=0.7, tr_locs=(), head_dropout=0.0):
    model = CvT(CVT13, drop_path_rate, tr_keep, tr_locs, head_dropout)
    sd = torch.load(path_bin, map_location="cpu", weights_only=True)
    new = {}
    for k, v in sd.items():
        if k.startswith("classifier."):
            continue                         # cabeca de 1000 classes descartada
        new[_map_hf_key(k)] = v
    missing, unexpected = model.load_state_dict(new, strict=False)
    allowed_missing = {"classifier.weight", "classifier.bias"}
    bad_missing = [m for m in missing if m not in allowed_missing and not m.startswith("scorers.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"[cvt] checkpoint nao encaixou: missing={bad_missing[:10]} "
                           f"unexpected={list(unexpected)[:10]}")
    return model
