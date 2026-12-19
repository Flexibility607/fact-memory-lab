"""Negative control. Swap the two unseen template conventions at evaluation only."""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from train import make_model,torch,F,np
from facts import SEEDS,HOLD,sample,mask
from identify import recode,choose,unpack
from analyze import stat


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"rebuilt"/"control")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with (ROOT/"results"/"mlp.csv").open(encoding="utf-8") as f:
        stored={int(r["seed"]):r for r in csv.DictReader(f) if
                r["step"]=="500" and r["width"]=="96" and r["mode"]=="aligned"}
    rows=[]
    for seed in SEEDS:
        (x,y),(hx,hy),_=sample(seed,"raw")
        key,_=choose(x,y)
        # Query forms stay 3 and 6. Only the address offsets used by these two
        # templates trade places. Neither training nor the learned rule changes.
        u,j=unpack(hx)
        assert set(j)==set(HOLD)
        delta=mask(HOLD[0])^mask(HOLD[1])
        code=((u^delta)<<4)|j
        bx=(2*((code[:,None]>>np.arange(11,-1,-1))&1)-1).astype(np.float32)
        assert set(map(tuple,hx))==set(map(tuple,bx))
        x=torch.from_numpy(recode(x,key)); y=torch.from_numpy(y)
        net,num=make_model("mlp",96,seed)
        opt=torch.optim.Adam(net.parameters(),lr=0.03,foreach=False)
        for i in range(500):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x),y).backward()
            opt.step()
        with torch.no_grad():
            def score(z):
                logits=net(torch.from_numpy(recode(z,key)))
                return int((logits.argmax(1)==torch.from_numpy(hy)).sum())
            standard,swapped=score(hx),score(bx)
        assert standard==int(stored[seed]["held_ok"])
        rows.append(dict(seed=seed,params=num,rule=key,n=len(hy),held_ok=standard,swapped_ok=swapped))
    with (args.out/"template_shift.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
    for k in ("held_ok","swapped_ok"):
        print(k,"mean, SE, 2.5%, 97.5%",stat([x[k]/x["n"] for x in rows]))


if __name__=="__main__":
    main()
