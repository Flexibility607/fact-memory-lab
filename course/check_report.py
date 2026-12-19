"""核对报告中补充的推导和实验统计。需要 Python 3.10 及以上和 NumPy。
正常运行只读取 course/data/、results/ 和 validation/ 中的记录。加 --write 可在 data/ 中写出 address_diagnostics.csv。
"""
from pathlib import Path
from collections import defaultdict, Counter
from math import log2, cos, pi, comb, floor, isclose, exp, log1p
from itertools import product
from statistics import mean
import csv
import sys
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
ROOT = DATA.parents[1]


def read(name):
    folders = (DATA, ROOT / "results", ROOT / "validation")
    records = [d / (name + ".csv") for d in folders if (d / (name + ".csv")).is_file()]
    if len(records) != 1:
        raise ValueError(f"Expected exactly one CSV for {name}, got {len(records)}")
    with records[0].open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def h2(p):
    return -p*log2(p)-(1-p)*log2(1-p) if 0<p<1 else 0.

def rate(d,k=10):
    return (log2(k)-h2(d)-d*log2(k-1)) if d<1-1/k else 0.

def inverse(r,k=10):
    if r>=log2(k): return 0.
    low,high=0.,1-1/k
    for _ in range(100):
        mid=(high+low)/2
        if rate(mid,k)>r: low=mid
        else: high=mid
    return high

def close(a,b,t=1e-8):
    if not isclose(a,b,abs_tol=t,rel_tol=0):
        raise AssertionError((a,b))

def calculations():
    for ij in range(2047):
        close((1+2*cos(2*pi*ij/3))/3, float(ij%3==0))
    for r in read("markov"):
        close(h2(float(r["flip_probability"])),float(r["entropy_rate_bits"]))
    for k in [1,3,10]:
        for x in product((0,1), repeat=10):
            s=sum(x[:k])
            y=max(0,s)+2*sum((-1)**i*max(0,s-i) for i in range(1,k))
            assert y==s%2
    print("Periodic images, 51 Markov points and 3 x 1024 XOR inputs: OK")
    digits=read("digits")
    xor=read("xor")
    for field,units,P in [('parity_accuracy',1,265),('digit_accuracy',10,610)]:
        h=min(int(r['width']) for r in digits if float(r[field])>=.95)
        assert (65+units)*h+units==P
    assert [min((int(r["parameters"]) for r in xor if float(r[f])>=.95),default=None)
            for f in ["first_accuracy","xor3_accuracy","xor10_accuracy"]]==[25,97,None]
    print("Binary RD:",[round(rate(d,2),9) for d in [0,.1,.2,.3,.5]])
    print("128 labels (lossless, 95%):",128*log2(10),128*rate(.05))
    for alpha in [.1,.25,.4,1,2]:
        A=2
        for eps in [.03,.1,.5]:
            P=(A/eps)**(1/alpha)
            close(A*P**(-alpha),eps)
    rr=read("reproduction")
    assert len(rr)==89 and all(int(r["matches"])==1 for r in rr)
    print("Published cells:",Counter(r["table"] for r in rr),Counter(r["field"] for r in rr))
    for r in rr:
        m,b,s=map(int,(r["M"],r["B"],r["c"]))
        d=inverse(b/m)
        result=dict(rate=b/m,seen=d,coverage=.9*(1-m/5000),
                    selective=.9*(1-min(m,floor(b/log2(10)))/5000),
                    all=.9+(d-.9)*m/5000,structured=.9+(d-.9)*m*s/5000,
                    covered=m*s,context=d)
        close(result[r["field"]],float(r["computed"]))
    d=inverse(.64)
    print("M=250, B=160:",d, .855+d/20,.45+d/2)
    assert 10**48<=2**160<10**49
    for n in [25,50,125,250]:
        b=n*16//25
        cdf=0
        avg=0
        for i in range(n):
            cdf+=comb(n,i)*9**i
            p=cdf/10**n
            avg+=exp(2**b*log1p(-p)) if p<1 else 0.
        print("n =",n,"b =",b,"random code mean:",avg/n)

def even(x):
    return 2*x+x.bit_count()%2
def mask(a,j):
    return even((a*j)%128)

def diagnostics():
    # Independently reconstruct the randomized experiment using the documented seed protocol.
    archive=read("identify")
    subset=[r for r in archive if r["hold"]=="3,6"]
    assert len(subset)==20 and len(archive)==100
    assert all(int(t['fitted_key'])==37 and float(t['min_entropy'])==0
               and int(t['identical_to_oracle'])==1 for t in archive)
    train=(0,1,2,4,5,7,8,9)
    stats=[]
    for t in subset:
        seed=int(t["seed"])
        labels=np.random.default_rng(seed).integers(10,size=256,dtype=np.int64)
        for mode,a,field in [("raw",0,"raw_entropy"),("aligned",int(t["fitted_key"]),"min_entropy"),("wrong",17,"wrong_entropy")]:
            counts=defaultdict(Counter)
            pairs=set()
            for j in train:
                for g in range(128):
                    e=even(g)
                    addr=e^mask(37,j)^mask(a,j)
                    counts[addr][int(labels[e])]+=1
                    pairs.add((addr,j))
            assert len(pairs)==1024 and len(counts)==128
            assert all(sum(c.values())==8 for c in counts.values())
            h=-sum(n*log2(n/8) for c in counts.values() for n in c.values())/1024
            close(h,float(t[field]))
            acc=sum(max(c.values()) for c in counts.values())/1024
            stats.append(dict(seed=seed,mode=mode,H_Y_given_address=round(h,10),
                H_Y_given_address_and_form=0,address_only_best_train_accuracy=acc))
    for mode in ["raw","aligned","wrong"]:
        r=[s for s in stats if s["mode"]==mode]
        print(mode,"H(Y|address), best address-only accuracy:",
              mean(s["H_Y_given_address"] for s in r),mean(s["address_only_best_train_accuracy"] for s in r))
    if "--write" in sys.argv:
        with (DATA/"address_diagnostics.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(stats)
    else:
        assert read("address_diagnostics")==[{k:str(v) for k,v in rec.items()} for rec in stats]
    assert (mask(37,3),mask(37,6),mask(37,3)^mask(37,6))==(222,189,99)
    assert [even(5)^mask(37,j) for j in [1,2]]==[65,159]
    print("Second best over 100 cases:",min(float(t["second_entropy"]) for t in archive))

def measurements():
    rows=read("mlp")
    assert len(rows)==31*3*20*4
    matches=defaultdict(list)
    main=[r for r in rows if int(r["step"])==500]
    for r in main:
        assert int(r["params"])==23*int(r["width"])+10
        matches[(r["width"],r["seed"])].append((r["mode"],r["labelhash"],r["initial"]))
    assert len(matches)==620 and all(len(g)==3 and len({s[1:] for s in g})==1 and
                                    len({s[0] for s in g})==3 for g in matches.values())
    def acc(r,spl):
        return int(r[spl+"_ok"])/int(r[spl+"_n"])
    for mode in ["raw","aligned","wrong"]:
        for step in (100,250,500,1000):
            z=defaultdict(list)
            for r in rows:
                if r["mode"]==mode and int(r["step"])==step:
                    z[int(r["params"])].append(acc(r,"seen"))
            p=min(k for k,g in z.items() if mean(g)>=.95)
            if step==500:
                print(mode, "P95, mean, count:",p,mean(z[p]),sum(v>=.95 for v in z[p]))
            assert any(t["arch"]=="mlp" and t["step"]==str(step) and t["split"]=="seen"
                       and t["mode"]==mode and float(t["target"])==.95 and int(t["first_params"])==p
                       for t in read("thresholds"))
        z=[r for r in main if r["mode"]==mode and r["width"]=="96"]
        assert len(z)==20
        print(mode, "P=2218, train, held, new:",[mean(acc(r,s) for r in z) for s in ("seen","held","unseen")])
    swap=read("template_shift")
    pairs=[(i,i^99) for i in range(256) if i.bit_count()%2==0 and i<(i^99)]
    assert len(pairs)==64 and len(swap)==20
    same=0
    for t in swap:
        labels=np.random.default_rng(int(t["seed"])).integers(10,size=256,dtype=np.int64)
        correct=sum(int(labels[i]==labels[j]) for i,j in pairs)
        assert int(t["held_ok"])==int(t["n"])==256 and int(t["swapped_ok"])==4*correct
        same+=correct
    assert same==119
    print("Same-label pairs after swapping:",same,"/ 1280. Exact matches for all 20 seeds.")
    print("Swapped",sum(int(t["swapped_ok"]) for t in swap),"/",sum(int(t["n"]) for t in swap))
    print("20-seed pairings, first thresholds: OK")
if __name__=="__main__":
    calculations()
    diagnostics()
    measurements()
