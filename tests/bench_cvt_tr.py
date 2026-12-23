"""Microbenchmark: onde o CvT-13 gasta tempo no treino e quanto a reducao de tokens economiza.
    v2/tools/incontainer.sh pt python3 /v2/tests/bench_cvt_tr.py
"""
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/v2/engine")
from cvt import CVT13, CvT  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
dev = "cuda"
B, S = 96, 299


def bench(fn, it=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1000


def step_fn(model, x, y, bf16):
    def f():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            out = model(x)
        loss = F.binary_cross_entropy_with_logits(out.float().squeeze(1), y)
        loss.backward()
        for p in model.parameters():
            p.grad = None
    return f


def stage_times(model, x, bf16):
    """fwd+bwd por estagio (eager), com eventos CUDA."""
    model.train()
    ev = []
    hooks = []
    for i, st in enumerate(model.stages):
        def pre(m, a, i=i):
            e = torch.cuda.Event(enable_timing=True); e.record(); ev.append((f"s{i}_in", e))
        def post(m, a, o, i=i):
            e = torch.cuda.Event(enable_timing=True); e.record(); ev.append((f"s{i}_out", e))
        hooks.append(st.embedding.register_forward_pre_hook(pre))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
        out = model(x)
        e1 = torch.cuda.Event(enable_timing=True); e1.record()
    out.float().sum().backward()
    e2 = torch.cuda.Event(enable_timing=True); e2.record()
    torch.cuda.synchronize()
    for h in hooks:
        h.remove()
    marks = [("start", e0)] + ev + [("fwd_end", e1)]
    res = {}
    for (a, ea), (b, eb) in zip(marks[:-1], marks[1:]):
        res[f"{a}->{b}"] = ea.elapsed_time(eb)
    res["bwd_total"] = e1.elapsed_time(e2)
    for p in model.parameters():
        p.grad = None
    return res


def main():
    x = torch.randn(B, 3, S, S, device=dev)
    y = torch.randint(0, 2, (B,), device=dev).float()
    full = CvT(CVT13, drop_path_rate=0.1).to(dev).train()
    tr = CvT(CVT13, drop_path_rate=0.1, tr_keep=0.7, tr_locs=(2, 5, 8)).to(dev).train()
    tr_agg = CvT(CVT13, drop_path_rate=0.1, tr_keep=0.5, tr_locs=(1, 4, 7)).to(dev).train()
    for bf16 in (False, True):
        tag = "bf16" if bf16 else "fp32"
        print(f"\n== {tag} eager (ms por passo fwd+bwd, lote {B}) ==")
        for name, m in (("completo", full), ("TR 0.7@2,5,8", tr), ("TR 0.5@1,4,7", tr_agg)):
            print(f"  {name:14s} {bench(step_fn(m, x, y, bf16)):7.1f} ms")
        print(f"  por estagio (completo, eager {tag}):")
        for k, v in stage_times(full, x, bf16).items():
            print(f"     {k:16s} {v:7.1f} ms")
        print(f"  por estagio (TR 0.7, eager {tag}):")
        for k, v in stage_times(tr, x, bf16).items():
            print(f"     {k:16s} {v:7.1f} ms")
    print("\n== bf16 + torch.compile ==")
    for name, m in (("completo", full), ("TR 0.7@2,5,8", tr), ("TR 0.5@1,4,7", tr_agg)):
        cm = torch.compile(m)
        print(f"  {name:14s} {bench(step_fn(cm, x, y, True), it=20, warm=3):7.1f} ms")
    # custo do aumento de dados na GPU (mesmo do motor)
    from train_pt import GpuAugment
    aug = GpuAugment("cvt13", 15.0, 0.1, 0, torch.device(dev), False)
    xu8 = torch.randint(0, 255, (B, S, S, 3), dtype=torch.uint8, device=dev)
    print(f"\n  aumento de dados na GPU: {bench(lambda: aug(xu8, True)):.1f} ms por lote")


if __name__ == "__main__":
    main()
