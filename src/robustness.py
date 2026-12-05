# two robustness checks for the report, run from the repo root with python src/robustness.py
# 1 the reworded distance results without the road distance tasks where the hand check found most meaning changes
# 2 city image and urban semantics without the items that have two identical correct options (e13)

import numpy as np

from stats import bootstrap, setup, signflip, sr, sr_weights, task_mean
from utils import BUILT, ROOT, read_jsonl

RES = ROOT / "score_results"
MODELS = {"f0": ["base15"], "ft": ["ft15_s0", "ft15_s1", "ft15_s2"], "notask": ["notask15"],
          "fair": ["fair15"], "full": ["full15"]}
FILES = {"D": "sample__ll", "opt": "topt__ll", "open": "topen__open", "para": "tpara__ll"}

res = {(n, c): {r["item_id"]: r for r in read_jsonl(RES / f"{n}__{f}.jsonl")}
       for ns in MODELS.values() for n in ns for c, f in FILES.items()}
sample = read_jsonl(BUILT / "eval" / "eval_sample.jsonl")

# check 1, same distance items as analyze.py
scored = set(res[("base15", "opt")]) & set(res[("base15", "open")]) & set(res[("base15", "para")])
dis = [it for it in sample if it["group"] == "SR" and it["kind"] == "dis" and it["item_id"] in scored]
feats = ["D", "opt", "para"]
# (name, model, condition, model to subtract or none)
measures = [(f"acc {m} {c}", m, c, None) for m in MODELS for c in feats] + [
    ("ft - f0 para", "ft", "para", "f0"), ("fair - f0 para", "fair", "para", "f0"),
    ("fair - ft para", "fair", "para", "ft"), ("ft - f0 opt", "ft", "opt", "f0"),
    ("fair - f0 opt", "fair", "opt", "f0")]


def check_para(items, label):
    s = setup(items)
    runs = {m: [np.array([[res[(n, c)][i]["correct"] for i in s["ids"]] for c in feats]) for n in ns]
            for m, ns in MODELS.items()}

    def val(a, m, c, b, idx):
        v = sr(s, a[m][feats.index(c)], idx)
        return v - sr(s, a[b][feats.index(c)], idx) if b else v

    est, lo, hi = bootstrap(s, lambda a, idx: np.array([val(a, m, c, b, idx) for _, m, c, b in measures]), runs)
    mean = {m: np.mean(v, axis=0) for m, v in runs.items()}
    w = sr_weights(s)
    print(f"\n{label}: {len(items)} items")
    for k, (name, m, c, b) in enumerate(measures):
        j = feats.index(c)
        p = f"  p={signflip(s, w * (mean[m][j] - mean[b][j]), B=9999)[1]:.4f}" if b else ""
        print(f"  {name:16s} {est[k]:.3f} [{lo[k]:.3f}, {hi[k]:.3f}]{p}")


print("check 1, reworded distance questions with and without the road distance tasks", flush=True)
check_para(dis, "all distance")
check_para([it for it in dis if "2rd_dis" not in it["task"]], "without aoi2rd_dis and poi2rd_dis")

# check 2, plain task mean like the paper on city image and urban semantics
print("\ncheck 2, city image and urban semantics without the duplicate answer items")
cius = [it for it in sample if it["group"] in ("CI", "US")]
s = setup(cius)
group = np.array([it["group"] for it in cius])
for name, f in [("base P_ll", "base15__sample__ll"), ("ft s0 P_ll", "ft15_s0__sample__ll"),
                ("ft s1 P_ll", "ft15_s1__sample__ll"), ("ft s2 P_ll", "ft15_s2__sample__ll"),
                ("base P_gen", "base15_cius__sample__gen"), ("ft s0 P_gen", "ft15_s0_cius__sample__gen")]:
    r = {x["item_id"]: x for x in read_jsonl(RES / f"{f}.jsonl")}
    ok = np.array([i in r for i in s["ids"]])
    c = np.array([float(r[i]["correct"]) if i in r else 0.0 for i in s["ids"]])
    dup = np.array([bool(r[i].get("dup_answer")) if i in r else False for i in s["ids"]])
    for g in ["CI", "US"]:
        keep = ok & (group == g)
        a, b = task_mean(s, c, keep), task_mean(s, c, keep & ~dup)
        print(f"  {name:12s} {g}  all {a:.3f}  without dup {b:.3f}  change {b - a:+.3f}  "
              f"dup items {int((keep & dup).sum())}, of them correct {int(c[keep & dup].sum())}")
