# makes the figures for the slides and report from analysis/rq_results.csv
# run from the repo root with python src/figures.py after src/analyze.py

import csv

import matplotlib.pyplot as plt
import numpy as np

from utils import ROOT

OUT = ROOT / "analysis" / "figures"
NAMES = {"f0": "base", "ft": "f_FT (3 seeds)", "notask": "f_notask", "fair": "f_fair", "full": "f_full",
         "rag": "base + coordinates", "gis": "GIS baseline"}

with open(ROOT / "analysis" / "rq_results.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))


def get(frame, split, measure):
    r = next(r for r in rows if r["frame"] == frame and r["split"] == split and r["measure"] == measure)
    return float(r["est"]), float(r["lo"]), float(r["hi"])


def bars(ax, groups, models, value, chance=None):
    # grouped bars with the bootstrap ci as error bars
    width = 0.8 / len(models)
    for j, m in enumerate(models):
        vals = [value(g, m) for g in groups]
        est = np.array([v[0] for v in vals])
        err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
        ax.bar(np.arange(len(groups)) + (j - (len(models) - 1) / 2) * width, est, width, yerr=err, capsize=2,
               label=NAMES[m])
    ax.set_xticks(np.arange(len(groups)))
    if chance:
        ax.axhline(chance, color="grey", linestyle="--", linewidth=1, label="chance")
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy")


OUT.mkdir(parents=True, exist_ok=True)
models = ["f0", "ft", "notask", "fair", "full"]
conds = [("D", "original"), ("opt", "fair options"), ("open", "no options"), ("para", "reworded"), ("fic", "fictional places")]


def dis_value(c, m):
    if c == "fic":
        return get("fictional dis", "all", f"acc {m} fictional")
    return get("distance", "all", f"acc {m} {c}")


# figure 1 the distance gain disappears where the rank trick cannot help
fig, ax = plt.subplots(figsize=(9, 4))
bars(ax, [c for c, _ in conds], models, dis_value, chance=0.25)
ax.set_xticklabels([n for _, n in conds])
ax.set_title("Distance questions, all cities")
ax.legend(fontsize=8, ncol=3)
fig.tight_layout()
fig.savefig(OUT / "distance_by_test.png", dpi=200)

# figure 2 how often each model picks the option the rank trick points to on fair options
fig, ax = plt.subplots(figsize=(7, 4))
vals = [get("distance", "all", f"RF {m} T_opt") for m in models]
ax.bar(range(len(models)), [v[0] for v in vals], capsize=3,
       yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
ax.axhline(0.25, color="grey", linestyle="--", linewidth=1, label="chance")
ax.set_xticks(range(len(models)))
ax.set_xticklabels([NAMES[m] for m in models], fontsize=8)
ax.set_ylim(0, 1)
ax.set_ylabel("share of answers that follow the rank trick")
ax.set_title("Rank trick use on fair options (T_opt), all cities")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "rule_following.png", dpi=200)

# figure 3 direction questions are the control because they have no rank trick
fig, ax = plt.subplots(figsize=(7, 4))
dconds = [("D", "original"), ("open", "no options"), ("para", "reworded")]
bars(ax, [c for c, _ in dconds], models, lambda c, m: get("direction", "all", f"acc {m} {c}"), chance=0.25)
ax.set_xticklabels([n for _, n in dconds])
ax.set_title("Direction questions (control), all cities")
ax.legend(fontsize=8, ncol=3)
fig.tight_layout()
fig.savefig(OUT / "direction_by_test.png", dpi=200)

# figure 4 rq4 classic gis against the language models
if any(r["frame"].startswith("rq4") for r in rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kind, title in zip(axes, ["dis", "dir"], ["distance", "direction"]):
        bars(ax, ["Beijing", "unseen"], ["f0", "ft", "rag", "gis"],
             lambda sp, m: get(f"rq4 {kind}", sp, f"acc {m} rq4"), chance=0.25)
        ax.set_xticklabels(["Beijing (trained on)", "London, New York, Paris"])
        ax.set_title(f"RQ4 {title} questions")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "rq4.png", dpi=200)
print("wrote figures to", OUT)
