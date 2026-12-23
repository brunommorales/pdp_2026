"""Testes das correcoes da bateria v2 (rodar no container PyTorch, numa GPU):
    v2/tools/incontainer.sh pt python3 /v2/tests/test_engine.py
Cada teste corresponde a um item do relatorio de revisao.
"""
import math
import sys

import numpy as np

sys.path.insert(0, "/v2/engine")
from common import (EpochSampler, WarmupCosine, epoch_geometry, eval_shard,  # noqa: E402
                    lr_scale_factor, threshold_at_sensitivity)

FAILS = []


def check(cond, msg):
    print(("  ok  " if cond else "  FALHA ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def t_sampler():
    print("[1] amostrador: ordem muda entre epocas e entre sementes; ranks particionam o lote global")
    n, B = 9350, 96
    for world in (1, 2, 4, 6, 8):
        imgs, steps = epoch_geometry(n, B, world)
        sams = [EpochSampler(n, imgs, B, world, r, seed=42) for r in range(world)]
        e0 = np.stack([s.epoch_indices(0) for s in sams], 1)   # [steps, world, B]
        e1 = np.stack([s.epoch_indices(1) for s in sams], 1)
        check(not np.array_equal(e0, e1), f"world={world}: ordem da epoca 0 != epoca 1")
        flat = e0.reshape(-1)
        check(len(np.unique(flat)) == imgs, f"world={world}: {imgs} imagens distintas por epoca")
    a = EpochSampler(n, 9216, B, 1, 0, seed=42).epoch_indices(3)
    b = EpochSampler(n, 9216, B, 1, 0, seed=43).epoch_indices(3)
    check(not np.array_equal(a, b), "semente 42 != semente 43 na mesma epoca")
    # mesma sequencia global em qualquer escala: lote global k = perm[k*B*W:(k+1)*B*W]
    g1 = EpochSampler(n, 9216, B, 1, 0, 42).epoch_indices(5).reshape(-1)
    g6 = np.stack([EpochSampler(n, 9216, B, 6, r, 42).epoch_indices(5) for r in range(6)], 1).reshape(-1)
    check(np.array_equal(g1, g6), "1 GPU e 6 GPUs veem a MESMA sequencia de imagens")


def t_geometry():
    print("[2] mesmo numero de imagens por epoca em todas as escalas")
    for n, alvo in ((9350, 9216), (59956, 59904)):
        vals = {w: epoch_geometry(n, 96, w)[0] for w in (1, 2, 3, 4, 6, 8)}
        check(len(set(vals.values())) == 1 and alvo in vals.values(), f"n={n}: {vals}")


def t_schedule():
    print("[3] escalonador por passo (defeito (c): retomada errada de LR)")
    steps, E = 96, 200
    s = WarmupCosine(3e-4, steps * E, 5 * steps, 0.01)
    lrs = np.array([s(i) for i in range(steps * E)])
    check(abs(lrs[5 * steps - 1] - 3e-4) < 1e-12, "fim do warmup = pico")
    check(abs(lrs[5 * steps] - 3e-4) < 1e-9, "1o passo do cosseno = pico (sem salto)")
    check(lrs.max() <= 3e-4 + 1e-15, "LR nunca passa do pico")
    check(np.all(np.diff(lrs[5 * steps:]) <= 1e-15), "monotono decrescente apos o warmup")
    check(abs(lrs[-1] - 3e-6) < 2e-9, f"LR final ~ 1% do pico ({lrs[-1]:.3e})")
    jumps = np.abs(np.diff(lrs)).max()
    check(jumps < 3e-4 / (5 * steps) + 1e-12, f"maior salto entre passos = {jumps:.2e}")
    check(abs(lr_scale_factor("sqrt", 6) - math.sqrt(6)) < 1e-12 and lr_scale_factor("linear", 8) == 8
          and lr_scale_factor("none", 8) == 1, "fatores de escala sqrt/linear/none")


def t_eval_shard():
    print("[4] fatias de avaliacao cobrem tudo exatamente uma vez, com preenchimento minimo")
    for n in (1650, 4816, 10552):
        for w in (1, 2, 4, 6, 8):
            parts = [np.concatenate(eval_shard(n, 96, w, r)[0]) for r in range(w)]
            allv = np.concatenate(parts)
            check(np.array_equal(allv[:n], np.arange(n)) and len(allv) - n <= w - 1
                  and len({len(p) for p in parts}) == 1,
                  f"n={n} world={w}: preenchimento {len(allv) - n} imagens")


def t_threshold():
    print("[5] limiar de 95% de sensibilidade fixado na validacao")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    s = np.clip(y * 0.3 + rng.normal(0.35, 0.2, 4000), 0, 1)
    thr, sens, spec = threshold_at_sensitivity(y, s, 0.95)
    sens_chk = ((s >= thr) & (y == 1)).sum() / (y == 1).sum()
    check(sens >= 0.95 and abs(sens_chk - sens) < 1e-9, f"limiar {thr:.4f} -> sens {sens:.4f}")
    # regressao (auditoria): com drop_intermediate o limiar saia abaixo do exato
    yy = np.array([1] * 20 + [0] * 20)
    ss = np.concatenate([np.linspace(0.9, 0.5, 20), np.linspace(0.45, 0.0, 20)])
    t2, s2, _ = threshold_at_sensitivity(yy, ss, 0.95)
    exato = np.sort(ss[yy == 1])[::-1][int(np.ceil(0.95 * 20)) - 1]
    check(abs(t2 - exato) < 1e-12 and abs(s2 - 0.95) < 1e-12, f"limiar exato {exato:.4f} (obtido {t2:.4f}, sens {s2:.3f})")


def t_fused_adamw():
    print("[6] AdamW fundido: recorte via grad_scale == clip_grad_norm_; found_inf pula o passo")
    import torch
    if not torch.cuda.is_available():
        print("  (sem GPU: pulado)"); return
    torch.manual_seed(0)
    dev = "cuda"
    m1 = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)).to(dev)
    m2 = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)).to(dev)
    m2.load_state_dict(m1.state_dict())
    o1 = torch.optim.AdamW(m1.parameters(), lr=1e-2, weight_decay=0.05, foreach=True)
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-2, weight_decay=0.05, fused=True)
    x = torch.randn(32, 64, device=dev) * 50
    for _ in range(3):
        for m in (m1, m2):
            m(x).pow(2).mean().backward()
        torch.nn.utils.clip_grad_norm_(m1.parameters(), 1.0)
        o1.step(); o1.zero_grad()
        g = [p.grad for p in m2.parameters()]
        tot = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(g)))
        o2.found_inf = (~torch.isfinite(tot)).float()
        o2.grad_scale = torch.clamp(tot / 1.0, min=1.0)
        o2.step(); o2.zero_grad()
    d = max((a - b).abs().max().item() for a, b in zip(m1.parameters(), m2.parameters()))
    check(d < 1e-5, f"recorte fundido == clip_grad_norm_ (max |dif| {d:.2e})")
    before = [p.detach().clone() for p in m2.parameters()]
    step_before = [o2.state[p]["step"].item() for p in m2.parameters()]
    m2(x).sum().backward()
    for p in m2.parameters():
        p.grad.fill_(float("nan"))
    o2.found_inf = torch.ones((), device=dev)
    o2.grad_scale = torch.ones((), device=dev)
    o2.step(); o2.zero_grad()
    same = all(torch.equal(a, b) for a, b in zip(before, m2.parameters()))
    step_after = [o2.state[p]["step"].item() for p in m2.parameters()]
    check(same and step_after == step_before, "lote nao finito: pesos e contador de passos intactos")


def t_token_reduction():
    print("[7] reducao de tokens treinavel (defeito (b)): gradiente nao nulo no pontuador")
    import torch
    from cvt import CVT13, CvT
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = CvT(CVT13, drop_path_rate=0.0, tr_keep=0.7, tr_locs=(2, 5, 8)).to(dev).train()
    x = torch.randn(4, 3, 128, 128, device=dev)
    y = torch.tensor([0.0, 1.0, 1.0, 0.0], device=dev)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x).squeeze(1), y)
    loss.backward()
    gs = {n: p.grad.abs().sum().item() for n, p in m.named_parameters() if n.startswith("scorers.")}
    check(len(gs) > 0 and all(v > 0 for v in gs.values()),
          f"{sum(v > 0 for v in gs.values())}/{len(gs)} tensores do pontuador com gradiente > 0")
    # regressao: pontuador com logits muito negativos (sigma(z) = 0 em FP32) nao gera NaN
    m.zero_grad()
    with torch.no_grad():
        for sc in m.scorers.values():
            sc.out_conv[-1].bias.fill_(-1000.0)
    out = m(x)
    torch.nn.functional.binary_cross_entropy_with_logits(out.squeeze(1), y).backward()
    finite = torch.isfinite(out).all().item() and all(torch.isfinite(p.grad).all().item()
                                                     for p in m.parameters() if p.grad is not None)
    check(finite, "logits do pontuador = -1000: forward e gradientes finitos (sem 0/0)")
    # regressao do colapso no teste de 200 epocas: o pontuador NAO pode mandar
    # gradiente para o backbone (entrada destacada) e os logits ficam limitados
    m.zero_grad(); m._debug = True; m._dbg_z = []
    out = m(x)
    zs = m._dbg_z; m._debug = False
    bb = [p for n, p in m.named_parameters() if not n.startswith(("scorers.", "classifier."))]
    g = torch.autograd.grad(sum(z.sum() for z in zs), bb, allow_unused=True, retain_graph=True)
    check(all(t is None or t.abs().max().item() == 0 for t in g),
          "logits do pontuador nao tem caminho de gradiente ate o backbone")
    check(max(z.abs().max().item() for z in zs) <= CvT.Z_MAX + 1e-4, "logits do pontuador limitados a +-Z_MAX")
    m.eval()
    with torch.no_grad():
        a, b = m(x), m(x)
    check(torch.equal(a, b), "avaliacao deterministica (top-k sem ruido)")
    m_full = CvT(CVT13, drop_path_rate=0.0, tr_locs=()).to(dev).eval()
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("scorers.")}
    m_full.load_state_dict(sd)
    m.tr_keep = 1.0
    with torch.no_grad():
        dif = (m(x) - m_full(x)).abs().max().item()
    check(dif < 1e-4, f"keep=1.0 reproduz o modelo sem poda (max |dif| {dif:.2e})")


def t_auditoria():
    print("[8] regressoes da auditoria (normalizacao, formato de memoria, BN da InceptionV3)")
    import torch
    from models_pt import NORM
    check(NORM["retfound"] == ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), "RETFound-Green normalizado com media/desvio 0,5")
    if not torch.cuda.is_available():
        print("  (sem GPU: resto pulado)"); return
    from train_pt import GpuAugment
    dev = torch.device("cuda")
    xu8 = torch.randint(0, 255, (4, 64, 64, 3), dtype=torch.uint8, device=dev)
    a0 = GpuAugment("inceptionv3", 15, 0.1, 0, dev, channels_last=False)
    a1 = GpuAugment("inceptionv3", 15, 0.1, 0, dev, channels_last=True)
    check(a0(xu8, False).is_contiguous() and a0(xu8, True).is_contiguous(),
          "base: treino e avaliacao em NCHW contiguo")
    check(a1(xu8, False).is_contiguous(memory_format=torch.channels_last), "opt: avaliacao em channels_last")
    import argparse
    from models_pt import build_model
    m = build_model(argparse.Namespace(model="inceptionv3", head_dropout=0.0, drop_path=0.0))
    bns = [x for x in m.modules() if isinstance(x, torch.nn.BatchNorm2d)]
    check(len(bns) == 94 and all(not b.weight.requires_grad for b in bns) and bns[0].momentum == 0.1,
          "InceptionV3: 94 BN com gamma congelado (Keras sem gamma) e momentum 0,1 (= 0,9 no Keras)")


if __name__ == "__main__":
    t_sampler(); t_geometry(); t_schedule(); t_eval_shard(); t_threshold()
    t_fused_adamw(); t_token_reduction(); t_auditoria()
    print("\nRESULTADO:", "TODOS OK" if not FAILS else f"{len(FAILS)} FALHA(S): {FAILS}")
    sys.exit(1 if FAILS else 0)
