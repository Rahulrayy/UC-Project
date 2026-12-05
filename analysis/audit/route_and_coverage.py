# checks what the route items measure, the distractor gaps and the geocoding coverage, run from the data folder
import json, csv, glob, sys, io, re, math, statistics as st
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(10**9)
CITIES = ["Beijing", "London", "NewYork", "Paris"]
load = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))

print("== 1. With-route direction: route-vector parser vs label")
UNIT = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
SEG = re.compile(r"for (\d+) meters from (\w+) to (\w+)")
def unit(word):
    x = sum(v[0] for k, v in UNIT.items() if k in word); y = sum(v[1] for k, v in UNIT.items() if k in word)
    n = math.hypot(x, y); return (x / n, y / n) if n else (0, 0)
def dir4(x, y):
    a = (math.degrees(math.atan2(x, y)) + 360) % 360  # same bins as angle2dir_4 in the paper code
    return "north" if a < 45 or a >= 315 else "east" if a < 135 else "south" if a < 225 else "west"
for city in CITIES:
    out = []
    for t in ["aoi2aoi", "poi2aoi", "poi2poi"]:
        ok = n = 0
        for x in load(f"CityEval/tasks/{city}/v2.3/{t}_dir_routine.csv"):
            segs = SEG.findall(x["question"])
            if not segs: continue
            X = sum(int(m) * unit(to)[0] for m, _, to in segs); Y = sum(int(m) * unit(to)[1] for m, _, to in segs)
            n += 1; ok += dir4(X, Y) == x[x["answer"]]
        out.append(f"{t}={ok / n:.2f} (n={n})")
    print(f"  {city:8} " + "  ".join(out))

print("\n== 2. With-route distance: sum of 'for N meters' equals the label?")
for city in CITIES:
    out = []
    for t in ["aoi2aoi", "poi2aoi", "poi2poi", "aoi2rd", "poi2rd"]:
        r = load(f"CityEval/tasks/{city}/v2.3/{t}_dis_routine.csv")
        ok = sum(abs(sum(int(m) for m in re.findall(r"for (\d+) meters", x["question"])) - float(x[x["answer"]])) < 1 for x in r)
        out.append(f"{t}={ok / len(r):.2f}")
    print(f"  {city:8} " + "  ".join(out))

print("\n== 3. No-route distance: answer size and gap to the nearest distractor")
for city in CITIES:
    ys, gaps = [], []
    for f in glob.glob(f"CityEval/tasks/{city}/v2.3/*_dis_noroutine.csv"):
        for x in load(f):
            y = float(x[x["answer"]]); others = [float(x[k]) for k in "ABCD" if k != x["answer"]]
            ys.append(y); gaps.append(min(abs(o - y) for o in others) / y if y > 0 else 0)
    q = st.quantiles(ys, n=4)
    print(f"  {city:8} n={len(ys):6} median answer={st.median(ys):.0f} m IQR=[{q[0]:.0f}, {q[2]:.0f}]  "
          f"median gap={st.median(gaps):.0%}  gap<=15%: {sum(g <= 0.15 for g in gaps) / len(gaps):.0%}")

print("\n== 4. Beijing: no-route items whose endpoints can be geocoded from CityQA (exact address match)")
d = json.load(open("CityInstruction/citygpt-Beijing-v24.6-SF-v2.3-alpaca.json", encoding="utf-8"))
C = re.compile(r"\(\s*(-?\d{1,3}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)\s*\)")
addr2coord = {}
for x in d:
    if x["source"] != "cwm_cityaddr_data_address": continue
    t, o = x["instruction"], x["output"]
    m = re.search(r"address:\s*(.*?),\s*please tell me the geographic coordinates", t)
    if m and C.search(o): addr2coord[m.group(1).strip()] = C.search(o).groups()
    if C.search(t) and not C.search(o): addr2coord[o.strip().rstrip(".")] = C.search(t).groups()
print(f"  address->coordinate pairs: {len(addr2coord)}")
P = re.compile(r"\(((?:inside [^()]*? )?on the [a-z]+ side of [^()]*?)\)")
for t in ["aoi2aoi_dir_noroutine", "poi2poi_dir_noroutine", "poi2aoi_dis_noroutine"]:
    r = load(f"CityEval/tasks/Beijing/v2.3/{t}.csv")[:2000]
    both = one = 0
    for x in r:
        addrs = [re.sub(r"^inside .*? (?=on the)", "", a).strip() for a in P.findall(x["question"])][:2]
        hits = sum(a in addr2coord for a in addrs); both += hits >= 2; one += hits >= 1
    print(f"  {t:24} items={len(r)}  both endpoints={both / len(r):.0%}  at least one={one / len(r):.0%}")
