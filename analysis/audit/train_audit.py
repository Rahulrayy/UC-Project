# checks the cityinstruction training files, run from the data folder
import json, csv, glob, os, sys, io, re, hashlib, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(10**9)
CITIES = ["Beijing", "London", "NewYork", "Paris"]
load = lambda c: json.load(open(f"CityInstruction/citygpt-{c}-v24.6-SF-v2.3-alpaca.json", encoding="utf-8"))
bj = load("Beijing")  # only the beijing file has a source field

print("== 1. Beijing training file: records per source")
for s, n in collections.Counter(x["source"] for x in bj).most_common():
    print(f"  {n:6}  {s}")

print("\n== 2. Numeric multiple-choice training items: rank of the correct answer")
OPT = re.compile(r"(?:^|[\s?.:])([A-H])[.:]\s?(-?\d+(?:\.\d+)?)\s*(?=\n|$|[A-H][.:])", re.M)
def answer_letter(out):
    m = re.findall(r"(?:Answer\s*[:：]?\s*|answer is\s*)\(?([A-H])\b", out)
    if m: return m[-1]
    m = re.match(r"\s*([A-H])[.\s]", out)
    return m.group(1) if m else None
stats = collections.defaultdict(collections.Counter)
for x in bj:
    opts = OPT.findall(x["instruction"])
    letters = [o[0] for o in opts]
    if len(opts) < 4 or len(set(letters)) != len(letters): continue
    a = answer_letter(x["output"])
    if a not in letters: continue
    rank = [o[0] for o in sorted(opts, key=lambda t: float(t[1]))].index(a) + 1
    stats[x["source"]]["n"] += 1
    stats[x["source"]][f"rank{rank}of{len(opts)}"] += 1
for s, c in sorted(stats.items(), key=lambda kv: -kv[1]["n"]):
    print(f"  {s:45} {dict(c)}")

print("\n== 3. Exact question-text overlap: Beijing training items sourced from eval CSVs vs Beijing CityEval")
norm = lambda s: re.sub(r"\s+", " ", s).strip()
qset = set()
for x in bj:
    if x["source"].endswith(".csv"):
        m = re.search(r"Question:\s*(.*?)\s*\n\s*A\.", x["instruction"], re.S)
        qset.add(norm(m.group(1)) if m else norm(x["instruction"]))
hit = tot = 0
for f in sorted(glob.glob("CityEval/tasks/Beijing/v2.3/*.csv")):
    qs = [norm(r["question"]) for r in csv.DictReader(open(f, encoding="utf-8"))]
    h = sum(q in qset for q in qs); hit += h; tot += len(qs)
    if h: print(f"  {os.path.basename(f)}: {h}/{len(qs)}")
print(f"  total {hit}/{tot}")

print("\n== 4. Records shared across city files (matched by hash of instruction+output)")
key = lambda x: hashlib.md5((x["instruction"] + "\x00" + x["output"]).encode("utf-8")).hexdigest()
label = {key(x): x["source"] for x in bj}
print(f"  Beijing: {len(bj)} records")
for c in CITIES[1:]:
    d = load(c)
    m = collections.Counter(label.get(key(x), "<unmatched>") for x in d)
    sf = sum(v for k, v in m.items() if k.endswith(".csv") or k.startswith("self-reasoning"))
    print(f"  {c}: {len(d)} records, has source field: {sum('source' in x for x in d)}, "
          f"matched to Beijing: {len(d) - m['<unmatched>']}, of which SF test-format (task CSV + CityReasoning): {sf}")
