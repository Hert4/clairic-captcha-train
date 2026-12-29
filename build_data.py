"""Mix real and synthetic rows into the training set: cap each source, drop empty labels, shuffle.

    python3 build_data.py real.jsonl syn.jsonl train.jsonl [cap=1500]"""
import collections, json, random, sys

real, syn, out = sys.argv[1:4]
cap = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
read = lambda p: [json.loads(l) for l in open(p)]
R = random.Random(3); by = collections.defaultdict(list)
for r in read(real): by[r["src"]].append(r)
rows = []
for v in by.values():
    R.shuffle(v); rows += v[:cap]
rows += read(syn)
R.shuffle(rows)
# empty labels teach the model to answer "" on hard images
rows = [r for r in rows if r["label"].strip()]
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), dict(collections.Counter(r["src"] for r in rows)))
