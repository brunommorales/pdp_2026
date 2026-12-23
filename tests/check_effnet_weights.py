"""Confere que tf_efficientnetv2_s.in1k (timm) e EfficientNetV2S (Keras) sao o MESMO checkpoint."""
import h5py, numpy as np, timm, torch
m = timm.create_model("tf_efficientnetv2_s.in1k", pretrained=True)
sd = {k: v.numpy() for k, v in m.state_dict().items()}
f = h5py.File("/w/keras/models/efficientnetv2-s_notop.h5", "r")
def find(name):
    out = []
    f.visititems(lambda n, o: out.append((n, o[()])) if isinstance(o, h5py.Dataset) and name in n else None)
    return out
pairs = [("stem_conv", "conv_stem.weight", lambda a: a.transpose(3, 2, 0, 1)),
         ("top_conv", "conv_head.weight", lambda a: a.transpose(3, 2, 0, 1)),
         ("stem_bn/gamma", "bn1.weight", lambda a: a), ("top_bn/moving_variance", "bn2.running_var", lambda a: a)]
for kname, tname, tr in pairs:
    cands = [v for n, v in find(kname) if (n.endswith("kernel:0") or "/" in kname)]
    a = tr(cands[0]); b = sd[tname]
    print(f"{kname:24s} vs {tname:18s} shape {a.shape} max|dif| = {np.abs(a - b).max():.3e}")
