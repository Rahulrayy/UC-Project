# checks the eval sample sizes, the gap cap ties and the lean training pool, run from the data folder
import csv, glob, os, sys, io, re, json, random, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(10**9)
CJK = re.compile(r"[㐀-鿿]")
def est(t):
    c = len(CJK.findall(t)); return (len(t) - c) / 4 + c / 1.4
OVER = 60
CITIES = ["Beijing", "London", "NewYork", "Paris"]

print("== 1. Evaluation sample sizes at 100 items per task per city")
full_items = full_tok = sr_items = sr_tok = ci2_items = ci2_tok = 0
small = []
for city in CITIES:
    for f in sorted(glob.glob(f"CityEval/tasks/{city}/v2.3/*.csv")):
        t = os.path.basename(f)[:-4]
        r = list(csv.DictReader(open(f, encoding="utf-8")))
        s = r[:100]
        tok = sum(est(x["question"] + " ".join(x.get(k, "") or "" for k in "ABCDEFGH")) + OVER for x in s)
        full_items += len(s); full_tok += tok
        if len(r) < 100: small.append(f"{city}/{t}={len(r)}")
        if "routine" in t: sr_items += len(s); sr_tok += tok
        if t in ("poi2coor", "road_length"): ci2_items += len(s); ci2_tok += tok
print(f"  full CityEval: {full_items} items, {full_tok/1e6:.2f}M tokens")
print(f"  SR (20 tasks): {sr_items} items, {sr_tok/1e6:.2f}M tokens;  poi2coor+road_length: {ci2_items} items, {ci2_tok/1e6:.2f}M")
print(f"  tasks with <100 items: {len(small)}: {', '.join(small)}")

print("\n== 2. Distance tasks: share of items whose nearest-distractor gap is at the 0.5 cap (ties break gap quartiles)")
for city in CITIES:
    out = []
    for s in ["aoi2aoi", "aoi2rd", "poi2aoi", "poi2poi", "poi2rd"]:
        r = list(csv.DictReader(open(f"CityEval/tasks/{city}/v2.3/{s}_dis_noroutine.csv", encoding="utf-8")))
        gaps = []
        for x in r:
            y = float(x[x["answer"]]); o = [float(x[k]) for k in "ABCD" if k != x["answer"]]
            gaps.append(round(min(abs(v - y) for v in o) / y, 4) if y > 0 else 0)
        cap = sum(g >= 0.4999 for g in gaps) / len(gaps)
        out.append(f"{s}={cap:.0%}")
    print(f"  {city:8} " + "  ".join(out))

print("\n== 3. Lean pool built from the Beijing file")
d = json.load(open("CityInstruction/citygpt-Beijing-v24.6-SF-v2.3-alpaca.json", encoding="utf-8"))
def tok(x): return est(x["instruction"] + x["output"] + "".join(a + b for a, b in (x.get("history") or [])))
def grp(s):
    if s.endswith(".csv"): return "template"
    if s.startswith("self-reasoning"): return "cityreasoning"
    if s == "cwm_citywalk_data_citywalk": return "citywalk"
    if s.startswith("cwm_"): return "city_other"
    if s.startswith("spatial-reasoning"): return "spatial"
    return "general"
G = collections.defaultdict(list)
for x in d: G[grp(x["source"])].append(x)
rng = random.Random(0)
walk = rng.sample(G["citywalk"], 10000)
gen_ok = [x for x in G["general"] if tok(x) <= 2048]
by_src = collections.defaultdict(list)
for x in gen_ok: by_src[x["source"]].append(x)
gen = []
for s, xs in by_src.items():                       # split by source, 2000 in total
    gen += rng.sample(xs, max(1, round(2000 * len(xs) / len(gen_ok))))
pool = G["city_other"] + walk + G["cityreasoning"] + G["template"] + G["spatial"] + gen
T = lambda xs: sum(tok(x) for x in xs)
print(f"  general items <= 2048 tokens: {len(gen_ok)}/{len(G['general'])}; slice drawn: {len(gen)} items, {T(gen)/1e6:.2f}M tokens")
print(f"  lean pool: {len(pool)} items, {T(pool)/1e6:.2f}M tokens")
OPT = re.compile(r"(?:^|[\s?.:])([A-H])[.:]\s?(-?\d+(?:\.\d+)?)\s*(?=\n|$|[A-H][.:])", re.M)
def rank_rule(x):
    s = x["source"]
    return s == "road_length.csv" or "_dis_" in s or (s.startswith("self-reasoning") and len(OPT.findall(x["instruction"])) >= 4)
rr = sum(rank_rule(x) for x in pool)
print(f"  rank-rule items: {rr}  share: full file {sum(rank_rule(x) for x in d)/len(d):.1%}, lean pool {rr/len(pool):.1%}")
R_src = [x for x in pool if grp(x["source"]) in ("city_other", "citywalk", "general")]
R = rng.sample(R_src, 7266); Rid = set(map(id, R))
fFT = [x for x in pool if id(x) not in Rid]
fnot = [x for x in pool if grp(x["source"]) != "template"]
print(f"  f_FT  (pool minus R drawn from city data + general only): {len(fFT)} items, {T(fFT)/1e6:.2f}M tokens")
print(f"  f_-task (pool minus template items):                    {len(fnot)} items, {T(fnot)/1e6:.2f}M tokens")
print(f"  CityReasoning items identical in both: {sum(grp(x['source'])=='cityreasoning' for x in fFT)} vs {sum(grp(x['source'])=='cityreasoning' for x in fnot)}")
