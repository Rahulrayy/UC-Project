# how much the sr eval items cluster by shared places, run from the data folder
import csv, sys, io, re, random, collections, statistics as st
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(10**9)
CITIES = ["Beijing", "London", "NewYork", "Paris"]
SHAPES = ["aoi2aoi", "aoi2rd", "poi2aoi", "poi2poi", "poi2rd"]
ADDR = re.compile(r"\((?:inside [^()]*? )?(on the [a-z]+ side of [^()]*?)\)")
FROM = re.compile(r"\bfrom [^()]*?\((?:inside [^()]*? )?(on the [a-z]+ side of [^()]*?)\)")
def addresses(q):          # the addresses in brackets are the place ids
    return {a.strip() for a in ADDR.findall(q)}
def origin(q):             # the place after from, the 2rd questions only name one place
    m = FROM.search(q)
    if m: return m.group(1).strip()
    a = ADDR.findall(q)
    return a[0].strip() if a else None
class UF:
    def __init__(s): s.p = {}
    def f(s, x):
        s.p.setdefault(x, x)
        while s.p[x] != x: s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def u(s, a, b): s.p[s.f(a)] = s.f(b)
rng = random.Random(0)
for city in CITIES:
    items = []                                 # one entry per sampled item, the route and no route rows are the same item
    for s in SHAPES:
        for kind in ["dir", "dis"]:
            r = list(csv.DictReader(open(f"CityEval/tasks/{city}/v2.3/{s}_{kind}_noroutine.csv", encoding="utf-8")))
            for x in rng.sample(r, min(100, len(r))):
                items.append((f"{s}_{kind}", addresses(x["question"]), origin(x["question"])))
    no_addr = sum(1 for _, a, _ in items if not a)
    # a: union find over any shared address across all sr tasks of the city
    uf = UF()
    for i, (_, A, _) in enumerate(items):
        uf.f(("item", i))
        for a in A: uf.u(("item", i), ("addr", a))
    comp = collections.Counter(uf.f(("item", i)) for i in range(len(items)))
    sizes = sorted(comp.values(), reverse=True)
    # b: cluster by the origin, the place after from
    orig = collections.Counter(o if o else f"none{i}" for i, (_, _, o) in enumerate(items))
    osz = sorted(orig.values(), reverse=True)
    def summ(z): return f"clusters={len(z):4} max={z[0]:3} mean={st.mean(z):4.2f} items_in_size>1={sum(v for v in z if v>1)/sum(z):4.0%}"
    print(f"{city:8} items={len(items)} (no address: {no_addr})")
    print(f"   (a) any shared address : {summ(sizes)}  top5={sizes[:5]}")
    print(f"   (b) origin location    : {summ(osz)}")
