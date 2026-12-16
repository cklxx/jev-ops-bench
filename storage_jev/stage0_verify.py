import importlib.metadata
import platform
import shutil
import subprocess
import sys
import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
if shutil.which("nvidia-smi"):
    print(subprocess.check_output(["nvidia-smi"]).decode())
else:
    print("NO_NVIDIA_SMI")

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"Device: {props.name} | Total VRAM: {total_b / 1024**3:.2f} GB | "
        f"Free VRAM: {free_b / 1024**3:.2f} GB | CC: {props.major}.{props.minor}"
    )

print(subprocess.check_output(["df", "-h", "/content"]).decode())

def get_ver(pkg):
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None

pkgs = ["transformers", "peft", "accelerate", "safetensors"]
for p in pkgs:
    print(f"{p}: {get_ver(p)}")

need_install = any(get_ver(p) is None for p in pkgs)
if not need_install:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "from transformers import AutoConfig; cfg = AutoConfig.from_pretrained('thinkingmachines/Inkling-2-Mini-Base'); print('CONFIG_OK:', cfg.model_type)",
        ],
        capture_output=True,
        text=True,
    )
    print("Subprocess AutoConfig check:", res.returncode, res.stdout.strip(), res.stderr.strip()[-400:])
    if res.returncode != 0:
        need_install = True

if need_install:
    print("Installing/upgrading transformers, peft, accelerate, safetensors...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate", "safetensors"]
    )
    for p in pkgs:
        print(f"Updated {p}: {get_ver(p)}")

import accelerate
import peft
import safetensors
import transformers
from transformers import AutoConfig

print(
    "Loaded versions -> transformers:",
    transformers.__version__,
    "| peft:",
    peft.__version__,
    "| accelerate:",
    accelerate.__version__,
)
cfg = AutoConfig.from_pretrained("thinkingmachines/Inkling-2-Mini-Base")
print("Verified AutoConfig:", type(cfg).__name__, "model_type:", cfg.model_type)
