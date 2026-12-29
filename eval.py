"""Exact-match eval through the real clairic runtime (case and spaces ignored). ADAPTER adds the LoRA delta to the backbone.

    MODEL=<clairic-flash dir> [ADAPTER=lora/step900] python3 eval.py <in.jsonl> <out.jsonl>"""
import json, os, sys, time
from pathlib import Path
import torch
from PIL import Image
M = os.environ["MODEL"]
sys.path.insert(0, M)
from clairic_model import load_release_model, systemone
model, proc = load_release_model(M, device="cuda", attn_implementation="sdpa")
FIELDS = {"captcha": {"type": "text", "instructions": "The exact characters shown in the CAPTCHA image, keeping letter case. If it is a math expression, the computed answer."}}

AD = os.environ.get("ADAPTER")
if AD:
    from safetensors.torch import load_file
    cfg = json.load(open(Path(AD) / "adapter_config.json")); sc = cfg["lora_alpha"] / cfg["r"]
    w = load_file(str(Path(AD) / "adapter_model.safetensors"))
    params = dict(model.backbone.named_parameters())
    n = 0
    with torch.no_grad():
        for k, A in w.items():
            if ".lora_A." not in k: continue
            Bm = w[k.replace(".lora_A.", ".lora_B.")]
            name = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")
            p = params[name]
            # p.data, not p: in-place on p breaks the runtime decoder graph
            p.data.add_((sc * (Bm.float() @ A.float())).to(p.device, p.dtype)); n += 1
    print("LoRA merged into", n, "matrices", flush=True)

def load(p):
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3]); return bg
    return im.convert("RGB")

rows = [json.loads(l) for l in open(sys.argv[1])]
out = open(sys.argv[2], "w"); ok = tot = 0
for r in rows:
    t = time.time()
    try:
        a = systemone(model, proc, {"state": "Read the attached CAPTCHA.", "images": [load(r["path"])], "fields": FIELDS})["answers"]["captcha"]
        r["pred"], r["conf"] = a.get("value"), a.get("confidence")
    except Exception as e:
        r["pred"], r["conf"] = f"ERR:{type(e).__name__}", None
        if tot < 2:
            import traceback; c = e.__cause__ or e; traceback.print_exception(type(c), c, c.__traceback__)
    r["ms"] = int(1000 * (time.time() - t))
    tot += 1; ok += str(r["pred"]).replace(" ", "").lower() == r["label"].replace(" ", "").lower()
    out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
    if tot % 100 == 0: print(tot, f"{ok / tot:.3f}", flush=True)
print("done", tot, f"{ok / max(tot, 1):.4f}", flush=True)
