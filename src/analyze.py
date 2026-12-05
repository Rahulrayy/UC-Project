# answers rq1 to rq3 from the likelihood results with the cluster bootstrap and sign flip test from stats.py
# run from the repo root with python src/analyze.py once the results are in score_results, takes a few minutes

import csv
import sys

import numpy as np

from stats import bootstrap, holm, setup, signflip, sr, sr_weights
from utils import BUILT, ROOT, read_jsonl

RES = ROOT / "score_results"
OUT = ROOT / "analysis"
MODELS = {"f0": ["base15"], "ft": ["ft15_s0", "ft15_s1", "ft15_s2"], "notask": ["notask15"],
          "fair": ["fair15"], "full": ["full15"]}
FILES = {"D": "sample__ll", "opt": "topt__ll", "open": "topen__open", "para": "tpara__ll", "fic": "fictional__ll"}
B = int(sys.argv[1]) if len(sys.argv) > 1 else 10000   # python src/analyze.py 200 for a quick test

res = {(n, c): {r["item_id"]: r for r in read_jsonl(RES / f"{n}__{f}.jsonl")}
       for ns in MODELS.values() for n in ns for c, f in FILES.items()}


def have(c):
    return set(res[("base15", c)])


# a measure is a dict from (model, condition, column) to its sign so it stays a plain weighted sum
def acc(m, c, k="correct"):
    return {(m, c, k): 1}


def minus(a, b):
    out = dict(a)
    for key, w in b.items():
        out[key] = out.get(key, 0) - w
    return out


def adv(m, c):
    # fine tuning advantage over the base model on one condition
    return minus(acc(m, c), acc("f0", c))


def drop(m, c):
    # how much of the advantage on the original questions is lost on condition c
    return minus(adv(m, "D"), adv(m, c))


def analyse(frame, split, items, feats, measures, models=MODELS):
    s = setup(items)
    runs = {m: [np.array([[res[(n, c)][i][k] for i in s["ids"]] for c, k in feats]) for n in ns]
            for m, ns in models.items()}

    def combo(a, coefs):
        return sum(w * a[m][feats.index((c, k))] for (m, c, k), w in coefs.items())

    est, lo, hi = bootstrap(s, lambda a, idx: np.array([sr(s, combo(a, co), idx) for _, _, co in measures]), runs, B=B)
    mean = {m: np.mean(v, axis=0) for m, v in runs.items()}
    w = sr_weights(s)
    rows = []
    for j, (kind, name, coefs) in enumerate(measures):
        p = signflip(s, w * combo(mean, coefs), B=B - 1)[1] if kind != "desc" else None
        # extra seed rule from the plan for the models with one seed, sd of the ft seeds on the same rows
        sig, extra = None, ""
        # not for the calibration rows which have their own check or the fictional direction control which should be zero
        if kind != "desc" and any(m in ("notask", "fair", "full") for m, _, _ in coefs) and \
                not name.startswith("calibration") and frame != "fictional dir":
            sig = max(np.std([sr(s, v[feats.index((c, k))]) for v in runs["ft"]], ddof=1) for _, c, k in coefs)
            extra = "yes" if abs(est[j]) < 4.2 * sig or lo[j] <= 0 <= hi[j] else "no"
        rows.append({"frame": frame, "split": split, "type": kind, "measure": name, "est": est[j], "lo": lo[j],
                     "hi": hi[j], "p": p, "seed_sd": sig, "extra_seeds": extra, "n": len(items)})
    return rows


sample = [it for it in read_jsonl(BUILT / "eval" / "eval_sample.jsonl") if it["group"] == "SR"]
fic = read_jsonl(BUILT / "eval" / "fictional.jsonl")
# a handful of items have no paraphrase so every frame keeps only items scored in all its conditions
dis = [it for it in sample if it["kind"] == "dis" and it["item_id"] in have("opt") & have("open") & have("para")]
dirs = [it for it in sample if it["kind"] == "dir" and it["item_id"] in have("open") & have("para")]

desc = [("desc", f"acc {m} {c}", acc(m, c)) for c in ["D", "opt", "open", "para"] for m in MODELS]
dis_measures = [
    ("primary", "RQ1 RF ft - f0 on T_opt", minus(acc("ft", "opt", "rule_hit"), acc("f0", "opt", "rule_hit"))),
    ("primary", "RQ2 delta_opt ft", drop("ft", "opt")),
    ("primary", "RQ3 fair advantage on T_opt", adv("fair", "opt")),
    ("secondary", "RQ1 RF notask - f0 on T_opt", minus(acc("notask", "opt", "rule_hit"), acc("f0", "opt", "rule_hit"))),
    ("secondary", "RQ2 A ft original", adv("ft", "D")),
    ("secondary", "RQ2 A ft T_opt", adv("ft", "opt")),
    ("secondary", "RQ2 A ft T_open", adv("ft", "open")),
    ("secondary", "RQ2 delta_open ft", drop("ft", "open")),
    ("secondary", "RQ2 A ft T_para (fair options)", adv("ft", "para")),
    ("secondary", "RQ2 template: ft - notask on T_opt", minus(acc("ft", "opt"), acc("notask", "opt"))),
    ("secondary", "RQ3 RF fair - f0 on T_opt", minus(acc("fair", "opt", "rule_hit"), acc("f0", "opt", "rule_hit"))),
    ("secondary", "RQ3 delta_open fair - delta_open ft", minus(drop("fair", "open"), drop("ft", "open"))),
    ("secondary", "RQ3 fair - ft on T_opt", minus(acc("fair", "opt"), acc("ft", "opt"))),
    ("secondary", "RQ3 A fair original", adv("fair", "D")),
    ("secondary", "calibration full - ft original", minus(acc("full", "D"), acc("ft", "D"))),
    ("secondary", "calibration full - ft T_opt", minus(acc("full", "opt"), acc("ft", "opt"))),
    ("secondary", "calibration RF full - ft", minus(acc("full", "opt", "rule_hit"), acc("ft", "opt", "rule_hit"))),
    ("secondary", "calibration RQ1 RF full - f0", minus(acc("full", "opt", "rule_hit"), acc("f0", "opt", "rule_hit"))),
    ("secondary", "calibration RQ2 delta_opt full", drop("full", "opt")),
] + desc + [("desc", f"RF {m} T_opt", acc(m, "opt", "rule_hit")) for m in MODELS]
dir_measures = [
    ("secondary", "RQ2 A ft original", adv("ft", "D")),
    ("secondary", "RQ2 delta_open ft", drop("ft", "open")),
    ("secondary", "RQ2 delta_para ft", drop("ft", "para")),
    ("secondary", "RQ2 template: ft - notask original", minus(acc("ft", "D"), acc("notask", "D"))),
    ("secondary", "RQ2 template: delta_para ft - delta_para notask", minus(drop("ft", "para"), drop("notask", "para"))),
    ("secondary", "RQ3 A fair original", adv("fair", "D")),
    ("secondary", "calibration full - ft original", minus(acc("full", "D"), acc("ft", "D"))),
] + [m for m in desc if m[2] and list(m[2])[0][1] != "opt"]
fic_measures = [("secondary", f"RQ1 knowledge free A {m}", adv(m, "fic")) for m in ["ft", "notask", "fair", "full"]] + \
               [("desc", f"acc {m} fictional", acc(m, "fic")) for m in MODELS]
kf_measures = [("secondary", f"RQ1 knowledge free A {m}", adv(m, "D")) for m in ["ft", "notask", "fair", "full"]]

rows = []
for split, keep in [("all", lambda c: True), ("Beijing", lambda c: c == "Beijing"), ("unseen", lambda c: c != "Beijing")]:
    print("running", split, flush=True)
    rows += analyse("distance", split, [it for it in dis if keep(it["city"])],
                    [("D", "correct"), ("opt", "correct"), ("opt", "rule_hit"), ("open", "correct"), ("para", "correct")],
                    dis_measures)
    rows += analyse("direction", split, [it for it in dirs if keep(it["city"])],
                    [("D", "correct"), ("open", "correct"), ("para", "correct")], dir_measures)
print("running knowledge free items", flush=True)
for kind in ["dis", "dir"]:
    rows += analyse(f"fictional {kind}", "all", [it for it in fic if it["kind"] == kind], [("fic", "correct")], fic_measures)
rows += analyse("unseen no route distance", "unseen", [it for it in dis if it["city"] != "Beijing" and not it["route"]],
                [("D", "correct")], kf_measures)

# rq4 on the geocodable no route items with the 1 km grid cells as clusters, gis is from rq4_gis.py
R4 = {"f0": ["base15"], "ft": MODELS["ft"], "rag": ["base15_rag"], "gis": ["gis"]}
for n, f in [("base15", "rq4__ll"), ("ft15_s0", "rq4__ll"), ("ft15_s1", "rq4__ll"), ("ft15_s2", "rq4__ll"),
             ("base15_rag", "rq4__ll"), ("gis", "rq4__gis")]:
    res[(n, "rq4")] = {r["item_id"]: r for r in read_jsonl(RES / f"{n}__{f}.jsonl")}
rq4_measures = [
    ("primary", "RQ4 rag - ft", minus(acc("rag", "rq4"), acc("ft", "rq4"))),
    ("secondary", "RQ4 gis - ft", minus(acc("gis", "rq4"), acc("ft", "rq4"))),
    ("secondary", "RQ4 gis - rag", minus(acc("gis", "rq4"), acc("rag", "rq4"))),
    ("secondary", "RQ4 rag - f0", adv("rag", "rq4")),
    ("secondary", "RQ4 ft - f0", adv("ft", "rq4")),
] + [("desc", f"acc {m} rq4", acc(m, "rq4")) for m in R4]
rq4 = read_jsonl(BUILT / "eval" / "rq4.jsonl")
print("running rq4", flush=True)
for split, keep in [("all", lambda c: True), ("Beijing", lambda c: c == "Beijing"), ("unseen", lambda c: c != "Beijing")]:
    for kind in ["dis", "dir"]:
        rows += analyse(f"rq4 {kind}", split, [it for it in rq4 if it["kind"] == kind and keep(it["city"])],
                        [("rq4", "correct")], rq4_measures, R4)

# holm over all the secondary tests together
sec = [r for r in rows if r["type"] == "secondary"]
for r, ph in zip(sec, holm([r["p"] for r in sec])):
    r["p_holm"] = ph

OUT.mkdir(exist_ok=True)
with open(OUT / "rq_results.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=["frame", "split", "type", "measure", "est", "lo", "hi", "p", "p_holm", "seed_sd",
                                       "extra_seeds", "n"])
    wr.writeheader()
    wr.writerows(rows)

for r in rows:
    if r["type"] != "desc":
        p = f"p={r['p']:.4f}" + (f" holm={r['p_holm']:.4f}" if "p_holm" in r else "")
        print(f"{r['frame']:24} {r['split']:8} {r['measure']:48} {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] {p} "
              f"{'extra seeds ' + r['extra_seeds'] if r['extra_seeds'] else ''}")
print("wrote", OUT / "rq_results.csv")
