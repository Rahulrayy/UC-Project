# checks the spatial reasoning task files of cityeval v2.3, run from the data folder
import csv, glob, os, sys, io, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(10**9)
CITIES = ["Beijing", "London", "NewYork", "Paris"]
SHAPES = ["aoi2aoi", "aoi2rd", "poi2aoi", "poi2poi", "poi2rd"]

def load(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))

print("== 1. Distance tasks: rank of the correct answer among the sorted options")
for city in CITIES:
    for s in SHAPES:
        r = load(f"CityEval/tasks/{city}/v2.3/{s}_dis_routine.csv")
        ranks = collections.Counter(sorted("ABCD", key=lambda k: float(x[k])).index(x["answer"]) + 1 for x in r)
        print(f"{city:8} {s}_dis  n={len(r):6}  " + " ".join(f"rank{k}={v / len(r):.2f}" for k, v in sorted(ranks.items())))

print("\n== 2. Distance items with an option <= 0 (route + no-route files)")
neg = tot = 0
for f in glob.glob("CityEval/tasks/*/v2.3/*_dis_*.csv"):
    for x in load(f):
        tot += 1
        neg += any(float(x[k]) <= 0 for k in "ABCD")
print(f"{neg}/{tot} = {neg / tot:.1%}")

print("\n== 3. Direction tasks: option sets and majority-answer share")
for city in CITIES:
    for s in SHAPES:
        r = load(f"CityEval/tasks/{city}/v2.3/{s}_dir_routine.csv")
        sets = {frozenset(x[k] for k in "ABCD") for x in r}
        maj = collections.Counter(x[x["answer"]] for x in r).most_common(1)[0]
        print(f"{city:8} {s}_dir  n={len(r):6}  distinct option sets={len(sets)}  majority={maj[0]} {maj[1] / len(r):.2f}")

print("\n== 4. Are route and no-route files the same items (same options and answer per row)?")
for city in CITIES:
    out = []
    for s in SHAPES:
        for kind in ["dir", "dis"]:
            a = load(f"CityEval/tasks/{city}/v2.3/{s}_{kind}_routine.csv")
            b = load(f"CityEval/tasks/{city}/v2.3/{s}_{kind}_noroutine.csv")
            same = sum(all(x[k] == y[k] for k in ["A", "B", "C", "D", "answer"]) for x, y in zip(a, b))
            out.append(f"{s}_{kind}={same}/{len(a)}" + ("" if len(a) == len(b) else f"(len {len(a)} vs {len(b)})"))
    print(f"{city:8} " + "  ".join(out))
