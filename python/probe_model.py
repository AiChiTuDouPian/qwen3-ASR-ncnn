"""Probe the Qwen3ASRModel object tree to get exact submodule access paths.
Run with: cuda_env python.exe probe_model.py
No inference, just structure.
"""
import sys, torch

MODEL_DIR = "F:/Qwen-ASR/modle"

print("loading model (local only) ...", flush=True)
from qwen_asr import Qwen3ASRModel
m = Qwen3ASRModel.from_pretrained(MODEL_DIR, local_files_only=True)
print("loaded. top-level type:", type(m).__name__, flush=True)

def walk(mod, prefix, depth, maxdepth=4):
    if depth > maxdepth:
        return
    for name, child in mod.named_children():
        p = f"{prefix}.{name}" if prefix else name
        nparam = sum(p.numel() for p in child.parameters(recurse=False))
        print("  " * depth + f"{name} :: {type(child).__name__}  (params={nparam})  -> {p}", flush=True)
        walk(child, p, depth + 1, maxdepth)

print("\n===== top children =====")
walk(m, "", 0, 1)

print("\n===== audio_tower children =====")
if hasattr(m, "model"):
    mt = m.model
    print("model type:", type(mt).__name__)
    walk(mt, "model", 0, 2)
elif hasattr(m, "thinker"):
    walk(m.thinker, "thinker", 0, 2)
else:
    print("neither model nor thinker attr; dir:", [a for a in dir(m) if not a.startswith("_")][:40])
