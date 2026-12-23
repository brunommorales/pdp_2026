import sys, torch
sys.path.insert(0, "/v2/engine")
from transformers import CvtForImageClassification
from cvt import load_cvt13, CvT
torch.manual_seed(0)
hf = CvtForImageClassification.from_pretrained("/w/cvt/cvt-13-384-22k").eval()
mine = load_cvt13("/w/cvt/cvt-13-384-22k/pytorch_model.bin", drop_path_rate=0.0).eval()
# copia a cabeca de 1000 classes para comparar logits? comparamos o CLS normalizado
x = torch.randn(2, 3, 299, 299)
with torch.no_grad():
    out = hf.cvt(x)
    cls_hf = hf.layernorm(out[1])            # (B,1,C)
    # meu: roda tudo menos o classificador
    feats = {}
    h = mine.layernorm.register_forward_hook(lambda m,i,o: feats.__setitem__("ln", o))
    mine(x); h.remove()
d = (cls_hf.squeeze(1) - feats["ln"]).abs().max().item()
print("max |diff| CLS normalizado (HF vs v2):", d, "escala", cls_hf.abs().mean().item())
# logits 1000 classes com a cabeca HF aplicada ao meu CLS
lg_hf = hf.classifier(cls_hf.squeeze(1)); lg_me = hf.classifier(feats["ln"])
print("argmax igual:", (lg_hf.argmax(1)==lg_me.argmax(1)).tolist(), "max|dlogit|", (lg_hf-lg_me).abs().max().item())
# TR: forward/backward e gradiente no pontuador
tr = load_cvt13("/w/cvt/cvt-13-384-22k/pytorch_model.bin", drop_path_rate=0.1, tr_keep=0.7, tr_locs=(2,5,8)).train()
y = tr(x); y.sum().backward()
g = [p.grad.abs().sum().item() for n,p in tr.named_parameters() if n.startswith("scorers.")]
print("TR logits", tuple(y.shape), "keep schedule", tr.keep_schedule(19*19))
print("grad |sum| por parametro dos pontuadores (deve ser > 0):", [round(v,6) for v in g[:4]], "... todos>0:", all(v>0 for v in g))
nparam = sum(p.numel() for p in mine.parameters())/1e6; print("params CvT-13 (M):", round(nparam,2))
