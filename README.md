# clairic-captcha-train

LoRA fine-tuning of [clairic-flash](https://huggingface.co/Cloudflare/clairic-flash) to read text and arithmetic CAPTCHAs. This is the recipe behind [PNPM244/clairic-flash-captcha](https://huggingface.co/PNPM244/clairic-flash-captcha).

No images or weights are included. Use it only on systems you are authorized to automate.

## Data format

One JSON object per line. For arithmetic, the label is the answer.

```json
{"path": "/data/a.png", "label": "LWuCmh", "src": "site_a"}
```

## Run

```bash
pip install -r requirements.txt
hf download Cloudflare/clairic-flash --local-dir clairic-flash
pip install -r clairic-flash/requirements.txt
export MODEL=$PWD/clairic-flash

python3 gen_syn.py 1500 2500                               # syn/*.png, syn.jsonl
python3 build_data.py real.jsonl syn.jsonl train.jsonl     # cap 1500 per source, drop empty labels
OUT=lora STEPS=900 SAVE=300 BS=16 LR=1e-4 python3 train.py
ADAPTER=lora/step900 python3 eval.py eval.jsonl pred.jsonl
python3 merge_lora.py lora/step900 clairic-flash-captcha
```

`gen_syn.py` needs `fc-list` and common Linux fonts. Output depends on the installed fonts.

## Results

Exact match, ignoring case and spaces. The training set had 13,852 rows, 4,000 of them synthetic.

| Set | Images | Base | LoRA, step 900 |
|---|---|---|---|
| eval (9 sources, all seen in training) | 1,202 | 67.2% | 82.9% |
| demo (44 sources) | 211 | 88.6% | 92.9% |

The demo set was also used to choose between runs, so its score is optimistic.

## Notes

- Flatten transparent images onto white. Otherwise the model sees a black image.
- Drop empty labels. 99 of them were enough to make an earlier run return empty answers.
- Without synthetic arithmetic, the model forgot how to solve math CAPTCHAs.
- The result is a CAPTCHA-only model. General extraction got worse: 62.5% to 60.8% on our internal test.

## License

Apache-2.0.
