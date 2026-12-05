# tries simple heuristics that never read the question on every city image and urban semantics task, run from the data folder
import csv, glob, os, sys, io, re, math, statistics as st
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(10**9)
L="ABCDEFGH"
def fnum(s):
    try: return float(str(s).strip())
    except: return None
def coords(s):
    p=str(s).split(",")
    if len(p)==2:
        try: return float(p[0]),float(p[1])
        except: return None
    return None
def toks(s): return set(re.findall(r"\w+", str(s).lower()))
def heuristics(x, ks):
    opts=[x[k] for k in ks]; H={}
    nums=[fnum(o) for o in opts]
    if all(n is not None for n in nums):
        order=sorted(range(len(ks)), key=lambda i:nums[i])
        for r in range(len(ks)): H[f"rank{r+1}"]=ks[order[r]]
    cs=[coords(o) for o in opts]
    if all(c is not None for c in cs):
        d=[sum(math.dist(cs[i],cs[j]) for j in range(len(cs))) for i in range(len(cs))]
        H["coord_medoid"]=ks[min(range(len(ks)),key=lambda i:d[i])]
    T=[toks(o) for o in opts]
    sim=[sum(len(T[i]&T[j])/max(1,len(T[i]|T[j])) for j in range(len(T)) if j!=i) for i in range(len(T))]
    H["str_medoid"]=ks[max(range(len(ks)),key=lambda i:sim[i])]
    H["str_outlier"]=ks[min(range(len(ks)),key=lambda i:sim[i])]
    q=toks(x["question"]); ov=[len(T[i]&q) for i in range(len(T))]
    H["max_q_overlap"]=ks[max(range(len(ks)),key=lambda i:ov[i])]
    H["min_q_overlap"]=ks[min(range(len(ks)),key=lambda i:ov[i])]
    ln=[len(str(o)) for o in opts]
    H["longest"]=ks[max(range(len(ks)),key=lambda i:ln[i])]; H["shortest"]=ks[min(range(len(ks)),key=lambda i:ln[i])]
    return H
groups={"CI":['aoi2addr','aoi_boundary_poi','aoi_poi','boundary_road','districts_poi_type','landmark_path','poi2addr','poi2coor','poi_aoi','road_arrived_pois','road_length','road_link','road_od'],
        "US":['aoi2type','aoi_group','landmark_env','poi2type','type2aoi','type2poi']}
print(f"{'city':8} {'grp':3} {'task':20} {'n':>6} {'k':>2} chance  best_heuristic(acc)")
for city in ["Beijing","London","NewYork","Paris"]:
    for g,tasks in groups.items():
        for t in tasks:
            r=list(csv.DictReader(open(f"CityEval/tasks/{city}/v2.3/{t}.csv",encoding="utf-8")))
            ks=[k for k in L if k in r[0] and r[0][k]!=""]
            sc={}
            for x in r:
                kk=[k for k in ks if x.get(k,"")!=""]
                for h,a in heuristics(x,kk).items(): sc[h]=sc.get(h,0)+(a==x["answer"])
            best=max(sc.items(),key=lambda kv:kv[1])
            flag="  <== SHORTCUT" if best[1]/len(r) > 1/len(ks)+0.15 else ""
            print(f"{city:8} {g:3} {t:20} {len(r):6} {len(ks):2} {1/len(ks):.2f}   {best[0]} ({best[1]/len(r):.2f}){flag}")
