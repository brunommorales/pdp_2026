"""O NVML expoe a potencia do MODULO (GPU + Grace + LPDDR) no GH200?"""
import time
import pynvml as nv
nv.nvmlInit()
h = nv.nvmlDeviceGetHandleByIndex(0)
FI_AVG = getattr(nv, "NVML_FI_DEV_POWER_AVERAGE", 185)
FI_INST = getattr(nv, "NVML_FI_DEV_POWER_INSTANT", 186)
scopes = {"GPU": getattr(nv, "NVML_POWER_SCOPE_GPU", 0), "MODULE": getattr(nv, "NVML_POWER_SCOPE_MODULE", 1),
          "MEMORY": getattr(nv, "NVML_POWER_SCOPE_MEMORY", 2)}
print("pynvml", getattr(nv, "__version__", "?"), "driver", nv.nvmlSystemGetDriverVersion())
for name, sc in scopes.items():
    for fid, fn in ((FI_AVG, "AVERAGE"), (FI_INST, "INSTANT")):
        try:
            v = nv.nvmlDeviceGetFieldValues(h, [(fid, sc)])[0]
            print(f"{name:7s} {fn:8s} ret={v.nvmlReturn} valor={v.value.uiVal / 1000.0:.1f} W")
        except Exception as exc:
            print(f"{name:7s} {fn:8s} erro: {exc!r}")
print("GPU power (nvmlDeviceGetPowerUsage):", nv.nvmlDeviceGetPowerUsage(h) / 1000.0, "W")
