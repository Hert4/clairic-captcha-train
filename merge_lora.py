"""Bake a LoRA adapter into the clairic-flash weights.

    MODEL=<clairic-flash dir> python3 merge_lora.py lora/step900 <out_dir>"""
import json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SRC = os.environ["MODEL"]; AD, OUT = sys.argv[1:3]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
cfg = json.load(open(f"{AD}/adapter_config.json")); sc = cfg["lora_alpha"] / cfg["r"]
w = load_file(f"{AD}/adapter_model.safetensors")
delta = {k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight"): (A, w[k.replace(".lora_A.", ".lora_B.")])
         for k, A in w.items() if ".lora_A." in k}
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(SRC):
    if f.startswith("model.safetensors-") or f == "__pycache__": continue
    s, d = f"{SRC}/{f}", f"{OUT}/{f}"
    shutil.copytree(s, d, dirs_exist_ok=True) if os.path.isdir(s) else shutil.copy2(s, d)
idx = json.load(open(f"{SRC}/model.safetensors.index.json")); done = 0
for shard in sorted(set(idx["weight_map"].values())):
    with safe_open(f"{SRC}/{shard}", "pt") as fh: meta = fh.metadata()
    t = load_file(f"{SRC}/{shard}")
    for k in list(t):
        if k in delta:
            A, B = delta[k]; p = t[k].to(DEV)
            p.add_((sc * (B.float().to(DEV) @ A.float().to(DEV))).to(p.dtype)); t[k] = p.cpu(); done += 1
    save_file(t, f"{OUT}/{shard}", metadata=meta); print(shard, "ok", flush=True)
assert done == len(delta) > 0, (done, len(delta))
print("merged", done)
