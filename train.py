"""LoRA fine-tune of clairic-flash for text CAPTCHAs. INSTR is the exact prompt the clairic runtime builds; do not edit it.

    MODEL=<clairic-flash dir> TRAIN=train.jsonl OUT=lora STEPS=900 SAVE=300 BS=16 LR=1e-4 python3 train.py"""
import json, math, os, random, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

M = os.environ["MODEL"]; OUT = Path(os.environ.get("OUT", "lora"))
STEPS = int(os.environ.get("STEPS", 900)); BS = int(os.environ.get("BS", 16)); LR = float(os.environ.get("LR", 1e-4))
INSTR = ('Extract the requested value from the supplied input, following the field instructions and scope. Return exactly one JSON scalar matching the field schema: quote and escape strings, write numbers without digit-group separators, and use null only when the value is unavailable and null is allowed. Zero is a present number. Preserve repeated source words and list entries. End immediately after the value.\n'
         'Field: captcha\nSchema: {"type":["string","null"]}\n'
         'Instructions: The exact characters shown in the CAPTCHA image, keeping letter case. If it is a math expression, the computed answer. Copy the complete printed value verbatim, including every digit, punctuation and suffix. Do not shorten, sanitize or canonicalize it.'
         '\n\nDocument:\nRead the attached CAPTCHA.')

proc = AutoProcessor.from_pretrained(M)
tok = proc.tokenizer
EOS = tok.convert_tokens_to_ids("<|im_end|>")

def load(p):
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3]); return bg
    return im.convert("RGB")

def build(img):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": INSTR}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return proc(text=[text], images=[img], return_tensors="pt")

def target(label):
    return tok.encode(json.dumps(label, ensure_ascii=False), add_special_tokens=False) + [EOS]

from peft import LoraConfig, get_peft_model
rows = [json.loads(l) for l in open(os.environ.get("TRAIN", "train.jsonl"))]
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                 target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)")
model = get_peft_model(model, cfg); model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
OUT.mkdir(parents=True, exist_ok=True)
log = open(OUT / "train.log", "a")
model.train(); random.seed(0); order = list(range(len(rows))); random.shuffle(order); pos = 0; t0 = time.time(); bad = 0
for step in range(STEPS):
    opt.zero_grad(); tot = 0.0
    for _ in range(BS):
        if pos >= len(order): random.shuffle(order); pos = 0
        r = rows[order[pos]]; pos += 1
        try:
            x = build(load(r["path"]))
        except Exception as e:
            bad += 1; continue
        tgt = torch.tensor([target(r["label"])])
        ids = torch.cat([x["input_ids"], tgt], 1).cuda()
        lab = torch.cat([torch.full_like(x["input_ids"], -100), tgt], 1).cuda()
        extra = {k: v.cuda() for k, v in x.items() if k not in ("input_ids", "attention_mask")}
        if "mm_token_type_ids" in extra:
            extra["mm_token_type_ids"] = torch.cat([extra["mm_token_type_ids"], torch.zeros_like(tgt).cuda()], 1)
        loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=lab, **extra).loss / BS
        loss.backward(); tot += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if step % 10 == 0 or step == STEPS - 1:
        s = f"step {step} loss {tot:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s bad {bad}"
        print(s, flush=True); log.write(s + "\n"); log.flush()
    if (step + 1) % int(os.environ.get("SAVE", 300)) == 0 or step == STEPS - 1:
        model.save_pretrained(OUT / f"step{step + 1}")
print("done", flush=True)
