"""Alguma InceptionV3 do timm tem os MESMOS pesos do Keras (inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5)?"""
import h5py, numpy as np, timm
f = h5py.File("/w/keras/models/inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5", "r")
ks = {}
f.visititems(lambda n, o: ks.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
k0 = [v for n, v in ks.items() if n.startswith("conv2d_1/") and "kernel" in n][0]           # 1a conv (3,3,3,32)
bm = [v for n, v in ks.items() if n.startswith("batch_normalization_1/") and "moving_mean" in n][0]
klast = [v for n, v in ks.items() if n.startswith("conv2d_94/") and "kernel" in n][0]     # ultima conv
for tag in ("tf_in1k", "tv_in1k", "gluon_in1k", "tf_adv_in1k"):
    try:
        m = timm.create_model(f"inception_v3.{tag}", pretrained=True)
    except Exception as exc:
        print(f"{tag:12s} indisponivel: {str(exc)[:80]}"); continue
    sd = {k: v.numpy() for k, v in m.state_dict().items()}
    a = sd["Conv2d_1a_3x3.conv.weight"]; b = k0.transpose(3, 2, 0, 1)
    c = sd["Conv2d_1a_3x3.bn.running_mean"]
    z = sd["Mixed_7c.branch_pool.conv.weight"]; zl = klast.transpose(3, 2, 0, 1)
    print(f"{tag:12s} 1a conv max|dif|={np.abs(a-b).max():.2e}  bn mean max|dif|={np.abs(c-bm).max():.2e}  "
          f"ultima conv shape {z.shape} vs {zl.shape} max|dif|={(np.abs(z-zl).max() if z.shape==zl.shape else float('nan')):.2e}")
