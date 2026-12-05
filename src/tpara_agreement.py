# reads the hand check of 100 paraphrases and prints how many keep the meaning
# fill same_meaning_annotator_1 in paraphrases/tpara_check.csv with 1/0 or yes/no, then python src/tpara_agreement.py
# annotator 2 is optional, if that column is filled too it also prints the agreement

import csv
from collections import Counter

from utils import ROOT

YES = {"1", "yes"}
NO = {"0", "no"}

with open(ROOT / "paraphrases" / "tpara_check.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
a = [r["same_meaning_annotator_1"].strip().lower() for r in rows]
assert set(a) <= YES | NO, "every row needs 1/0 or yes/no from annotator 1"
a = [x in YES for x in a]
print(f"same meaning for {sum(a)}/{len(a)}")

# which tasks the bad ones come from, task is the middle part of the item id
task = [r["item_id"].split("/")[1].replace("_noroutine", "") for r in rows]
total, bad = Counter(task), Counter(t for t, x in zip(task, a) if not x)
for t in sorted(total):
    print(f"  {t:10s} {total[t] - bad[t]}/{total[t]} ok")
print("not same meaning:", [r["item_id"] for r, x in zip(rows, a) if not x])

b = [r["same_meaning_annotator_2"].strip().lower() for r in rows]
if all(b):
    from sklearn.metrics import cohen_kappa_score
    b = [x in YES for x in b]
    print(f"annotator 2 says same meaning for {sum(b)}/{len(b)}")
    print(f"both agree on {sum(x == y for x, y in zip(a, b))}/{len(a)}, cohen kappa {cohen_kappa_score(a, b):.2f}")
