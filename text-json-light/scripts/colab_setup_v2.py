#!/usr/bin/env python3
"""Install verified Unsloth + Gemma 4 Vision + XGrammar stack inside Google Colab."""

import importlib.metadata as _md
import subprocess
import torch

cc = torch.cuda.get_device_capability(0)
print(
    "GPU:",
    torch.cuda.get_device_name(0),
    round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
    f"GB | sm_{cc[0]}{cc[1]} | hardware_bf16:",
    bool(torch.cuda.is_bf16_supported() and cc[0] >= 8),
    flush=True,
)
print("PyTorch:", torch.__version__, flush=True)
print(subprocess.check_output(["df", "-h", "/content"]).decode(), flush=True)


def run(cmd: str) -> None:
    print(">>>", cmd, flush=True)
    subprocess.check_call(cmd, shell=True)


run('pip install -q sentencepiece protobuf "datasets==4.3.0" "huggingface_hub>=0.34.0" matplotlib xgrammar')
run("pip install -q --no-deps unsloth_zoo bitsandbytes accelerate peft trl triton unsloth")
run("unsloth install-kernels")
run('pip install -q --no-deps --upgrade "torchao>=0.16.0"')
run('pip install -q --no-deps transformers==5.5.0 "tokenizers>=0.22.0,<=0.23.0"')
run('pip install -q "huggingface_hub>=1.5.0,<2.0"')
run("pip install -q --no-deps --upgrade timm")

try:
    _tv = tuple(int(x) for x in _md.version("torch").split("+")[0].split(".")[:2])
except Exception:
    _tv = (2, 11)
_torchcodec = {
    (2, 11): "torchcodec>=0.11.0",
    (2, 10): "torchcodec==0.10.*",
    (2, 9): "torchcodec==0.9.*",
    (2, 8): "torchcodec==0.7.*",
    (2, 7): "torchcodec==0.5.*",
}.get(_tv, "torchcodec>=0.12.0" if _tv >= (2, 12) else "torchcodec")
run(f'pip install -q "{_torchcodec}"')

import xgrammar as xgr
print("xgrammar version:", getattr(xgr, "__version__", "installed"), flush=True)
print("COLAB V2 SETUP COMPLETE!", flush=True)
