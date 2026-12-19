"""Summarize paired runs without pooling repeated templates as independent units."""
from __future__ import annotations
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np
from facts import MODES, SEEDS, HOLD, labels
from theory import comparison, rate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results"
DIRECTIONS = ("seen","held","unseen")
B = 10000
DEFAULT_HOLD = ",".join(map(str, HOLD))
RANGES = {}


def read(name):
    with name.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with name.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def r(x):
    return round(float(x), 9)


def indices(n):
    # Same resampled seeds for all three modes and every width in a given panel.
    if n not in RANGES:
        rng = np.random.default_rng(20261218)
        RANGES[n] = rng.integers(0, n, (B, n))
    return RANGES[n]


def interval(x):
    x = np.asarray(x, dtype=float)
    avg = x[indices(len(x))].mean(1)
    return list(map(r, np.quantile(avg, [.025,.975])))


def stat(x):
    x = np.asarray(x, dtype=float)
    return [r(x.mean()),r(x.std(ddof=1)/math.sqrt(len(x))), *interval(x)]


def process(data, expected):
    panels, pairings = defaultdict(dict), defaultdict(dict)
    records, paired, thresholds = [], [], []
    for row in data:
        a,w,p,s,t = (row["arch"],*map(int,[row["width"],row["params"],row["seed"],row["step"]]))
        m = row["mode"]
        assert p == (23*w+10 if a=="mlp" else 8*w*w+44*w+10)
        assert row["hold"] == DEFAULT_HOLD
        key = (a,t,p,w,m)
        assert s not in panels[key]
        panels[key][s] = row
        pairings[(a,t,w,s)][m] = (row["initial"],row["labelhash"])
    assert all(set(pair)==set(MODES) and len(set(pair.values()))==1 for pair in pairings.values())
    by_width = defaultdict(dict)
    result = defaultdict(list)
    for (a,t,p,w,m), group in sorted(panels.items()):
        assert sorted(group)==sorted(expected[a]),(a,t,p,w,m,len(group))
        ordered = [group[s] for s in expected[a]]
        result_key = f"{a}-{t}"
        if not result[result_key] or result[result_key][-1]["p"]!=p:
            result[result_key].append(dict(p=p,w=w))
        obj = result[result_key][-1]
        obj[m]={}
        for split in DIRECTIONS:
            n = int(ordered[0][split+"_n"])
            correct = [int(v[split+"_ok"]) for v in ordered]
            assert n==dict(seen=1024,held=256,unseen=1280)[split]
            assert all(0<=x<=n for x in correct)
            x = np.array(correct)/n
            ce = np.mean([float(v[split+"_ce_bits"]) for v in ordered])
            detail=stat(x)
            obj[m][split] = [*detail, correct]
            records.append(dict(arch=a,step=t,width=w,params=p,mode=m,split=split,seeds=len(x),
                n_per_seed=n,mean=detail[0],se=detail[1],ci025=detail[2],ci975=detail[3],
                runs_ge_95=int((x>=.95).sum()),mean_ce_bits=r(ce)))
            by_width[(a,t,p,w,split)][m] = x
    for (a,t,p,w,split), groups in sorted(by_width.items()):
        for other in ("raw","wrong"):
            delta = groups["aligned"]-groups[other]
            avg,se,lo,hi = stat(delta)
            paired.append(dict(arch=a,step=t,width=w,params=p,split=split,contrast="aligned-"+other,
                seeds=len(delta),delta=avg,se=se,ci025=lo,ci975=hi))
    for key, points in result.items():
        a,t=key.split("-")
        for split in DIRECTIONS:
            for m in MODES:
                for target in (.8,.9,.95,.99):
                    row=next((pt for pt in points if pt[m][split][0]>=target),None)
                    robust=next((pt for pt in points if pt[m][split][2]>=target),None)
                    thresholds.append(dict(arch=a,step=t,split=split,mode=m,target=target,
                     first_width=row["w"] if row else "",first_params=row["p"] if row else "",
                     mean=row[m][split][0] if row else "",
                     ci_low_ge_target_params=robust["p"] if robust else ""))
    return dict(result),records,paired,thresholds


def load_summary(out):
    raw = read(out/"load.csv")
    assert len(raw)==72
    result=[]
    for reference in read(ROOT/"data"/"table16.csv"):
        q = int(reference["queries"])
        entry = {"q":q, "facts":int(reference["shared_facts"])}
        for which in ("independent","shared"):
            rows = [t for t in raw if int(t["queries"])==q and t["mode"]==which and t["step"]=="500"]
            assert [int(v["seed"]) for v in rows] == list(SEEDS[:3])
            assert all(int(v["facts"])==int(reference[which+"_facts"]) for v in rows)
            errors = [int(v["direct_errors"])/q for v in rows]
            entry[which]=[r(np.mean(errors)), r(np.std(errors,ddof=1)/math.sqrt(3)),
                 float(reference["paper_"+which]), float(reference["paper_"+which+"_se"])]
        result.append(entry)
    return result


def folds_summary(out, primary):
    raw = read(out/"folds.csv")
    raw.extend(x for x in primary if x["arch"]=="mlp" and x["step"]=="500" and x["width"] in ("16","96"))
    assert len(raw)==600
    records=[]
    for hold in sorted({x["hold"] for x in raw}):
        for width in ("16","96"):
            for mode in MODES:
                rows = [t for t in raw if t["hold"]==hold and t["mode"]==mode and t["width"]==width]
                assert {int(t["seed"]) for t in rows} == set(SEEDS) and len(rows)==len(SEEDS)
                values = {k:r(np.mean([int(t[k+"_ok"])/int(t[k+"_n"]) for t in rows])) for k in DIRECTIONS}
                records.append(dict(held_pair=hold, width=int(width),mode=mode,**values))
    save(out/"fold_summary.csv",records)
    return records


def run(out=OUT):
    from train import VERIFY_SEEDS, jobs
    for suite in ("mlp","att","verify","folds"):
        rows=read(out/(suite+".csv"))
        assert len(rows)==sum(len(job[-1]) for job in jobs(suite)),suite
    primary = read(out/"mlp.csv")+read(out/"att.csv")
    panels,records,paired,thresholds = process(primary,{"mlp":SEEDS,"att":SEEDS[:10]})
    save(out/"summary.csv", records)
    save(out/"paired.csv", paired)
    save(out/"thresholds.csv", thresholds)
    _,verify,_,_ = process(read(out/"verify.csv"),{"mlp":VERIFY_SEEDS})
    save(out/"verify_summary.csv",verify)
    v = [x for x in verify if x["split"]=="seen"]
    keys = read(out/"identify.csv")
    assert len(keys)==100 and all(row["identical_to_oracle"]=="1" for row in keys)
    reproduce = list(comparison())
    assert len(reproduce)==89 and all(x["matches"] for x in reproduce)
    folds = folds_summary(out,primary)
    db = dict(panels=panels,load=load_summary(out),test=v,folds=folds,
       paired=[x for x in paired if x["step"]==500 and x["width"] in (16,96) and x["contrast"]=="aligned-raw"],
       provenance=read(ROOT/"data"/"paper.csv"), checks=len(reproduce),
       keyCount=len(keys),gap=min(float(row["second_entropy"]) for row in keys),
       labels={str(s):labels(s).tolist() for s in SEEDS[:3]},
       seeds=list(SEEDS), bit95=r(128*rate(.05)),
       resamples=B)
    with (out/"web-data.json").open("w",encoding="utf-8") as f:
        json.dump(db,f,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    for row in thresholds:
        if row["target"]==.95 and row["step"]=="500":
            print(row)
    print("New-seed 95% checks:")
    for m in MODES:
        print(m,next((row for row in v if row["mode"]==m and row["mean"]>=.95),None))
    print(db["load"])
    return db


if __name__=="__main__":
    run()
