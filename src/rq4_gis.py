# classic gis baseline for rq4, direction from the bearing and distance from the straight line times a circuity factor
# the circuity factor is fitted on beijing only like in the plan, run from the repo root with python src/rq4_gis.py

import math

import numpy as np

from utils import BUILT, ROOT, read_jsonl, write_jsonl

ANGLE = {"north": 0, "northeast": 45, "east": 90, "southeast": 135, "south": 180, "southwest": 225, "west": 270,
         "northwest": 315}


def straight(o, t):
    # haversine distance in meters between two lon lat points
    lon1, lat1, lon2, lat2 = map(math.radians, [o[0], o[1], t[0], t[1]])
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(a))


def bearing(o, t):
    # compass bearing from o to t in degrees
    lon1, lat1, lon2, lat2 = map(math.radians, [o[0], o[1], t[0], t[1]])
    x = math.sin(lon2 - lon1) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(lon2 - lon1)
    return math.degrees(math.atan2(x, y)) % 360


items = read_jsonl(BUILT / "eval" / "rq4.jsonl")
# circuity is how much longer the walk is than the straight line, the median over beijing distance items
ratios = [float(it["options"][it["answer"]]) / straight(it["origin_xy"], it["target_xy"]) for it in items
          if it["city"] == "Beijing" and it["kind"] == "dis" and straight(it["origin_xy"], it["target_xy"]) > 0]
circuity = float(np.median(ratios))
print(f"circuity factor {circuity:.2f} from {len(ratios)} beijing items")

rows = []
for it in items:
    o, t = it["origin_xy"], it["target_xy"]
    if it["kind"] == "dir":
        b = bearing(o, t)
        # the option whose angle is closest to the bearing
        pred = min(it["options"], key=lambda k: min(abs(b - ANGLE[it["options"][k]]), 360 - abs(b - ANGLE[it["options"][k]])))
    else:
        guess = max(straight(o, t) * circuity, 1.0)
        # some poi2poi distractors are zero or below because of the minus 1000 rule
        pred = min(it["options"], key=lambda k: abs(math.log(max(float(it["options"][k]), 1.0) / guess)))
    rows.append({"item_id": it["item_id"], "cluster_id": it["cluster_id"], "cond": "rq4", "model": "gis",
                 "protocol": "gis", "gold": it["answer"], "prediction": pred, "correct": float(pred == it["answer"])})
write_jsonl(ROOT / "score_results" / "gis__rq4__gis.jsonl", rows)
for city in ["Beijing", "London", "NewYork", "Paris"]:
    for kind in ["dir", "dis"]:
        sel = [r["correct"] for r, it in zip(rows, items) if it["city"] == city and it["kind"] == kind]
        print(f"{city:8} {kind}  {np.mean(sel):.3f}  ({len(sel)} items)")
