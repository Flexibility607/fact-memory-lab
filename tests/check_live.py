"""Use Node and Torch float64 to audit the browser trainer, including Adam."""
from pathlib import Path
import csv, json, subprocess, sys
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from facts import labels,sample,SEEDS,mask
from identify import choose
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

NODE = r"""
const m=require('./web/live.js');
const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const {seed,labels,w,key}=input, train=m.rawTable(labels,key,'seen');
const a=m.estimate(train)[0], x=m.features(train,a.a);
const net=m.initModel(w,seed), snapshots=[];
for(let t=0;t<=10;t++){
  if(t>0)m.step(net,x);
  snapshots.push({v:Array.from(net.v),ok:m.evaluate(net,x).ok});
}
const tests=[];
const held=m.rawTable(labels,key,'held'),swapped=m.rawTable(labels,key,'swapped');
for(let rule=0;rule<128;rule++){
 const y=m.rawTable(labels,rule,'seen');
 const rank=m.estimate(y);
 tests.push([rank[0].a,rank[0].h,rank[1].h]);
}
console.log(JSON.stringify({snapshots,a,tests,x:Array.from(x.x),y:Array.from(x.y),
   held:Array.from(held.inputs),shift:Array.from(swapped.inputs),equal:held.y.every((v,i)=>v===swapped.y[i])}));
"""
def weights(model):
    return np.concatenate([p.detach().numpy().ravel() for p in
        [model[0].weight,model[0].bias,model[2].weight.T,model[2].bias]])


def audit():
    for seed,w in zip(SEEDS[:3],(11,16,64)):
        task = dict(seed=seed,labels=labels(seed).tolist(),w=w,key=37)
        obj=json.loads(subprocess.run(["node","-e",NODE],cwd=ROOT,
             input=json.dumps(task),text=True,capture_output=True,check=True).stdout)
        assert all(v[0]==i and v[1]==0 and v[2]>0 for i,v in enumerate(obj['tests']))
        expected_shift=[u^((mask(3)^mask(6))<<4) for u in obj["held"]]
        assert obj["equal"] and expected_shift==obj["shift"] and sorted(expected_shift)==sorted(obj["held"])
        X,y=sample(seed,'aligned')[0]
        assert np.array_equal(obj['x'],X.ravel()) and np.array_equal(obj['y'],y)
        X=torch.from_numpy(X).double()
        y=torch.from_numpy(y)
        p=obj["snapshots"][0]["v"]
        net=nn.Sequential(nn.Linear(12,w),nn.ReLU(),nn.Linear(w,10)).double()
        with torch.no_grad():
            for t,u in zip(net.parameters(),(np.reshape(p[:12*w],(w,12)),p[12*w:13*w],
                          np.reshape(p[13*w:23*w],(w,10)).T,p[23*w:])):
                t.copy_(torch.tensor(u,dtype=torch.float64))
        opt=torch.optim.Adam(net.parameters(),lr=.03,foreach=False)
        max_error=0.
        for i,r in enumerate(obj["snapshots"]):
            if i:
                opt.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(net(X),y).backward()
                opt.step()
            diff=np.max(np.abs(weights(net)-r["v"]))
            max_error=max(diff,max_error)
            assert diff < 1e-10,(seed,i,diff)
            assert int((net(X).argmax(1)==y).sum())==r["ok"]
        print(f"seed {seed}, h={w}: all 128 rule IDs, training set, 10 Adam steps OK. max |weight diff|={max_error:.3g}")
    # Replay the actual classroom preset using the JS kernel and compare every
    # correct count in the CSV downloaded from the standalone page.
    code=r"""
    const m=require('./web/live.js');
    const labels=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
    const rows=[];
    m.simulate({labels,seed:3407,width:96,key:37,steps:500},point=>{
      if(point.kind==='key'){if(point.learned!==37)throw new Error('wrong coefficient');return;}
      for(let j=0;j<2;j++)for(let i=0;i<4;i++){
        const v=point.scores[j][i];
        rows.push([point.t,['raw','aligned'][j],['seen','held','unseen','swapped'][i],v.ok,v.n]);
      }
    });
    console.log(JSON.stringify(rows));
    """
    rows=json.loads(subprocess.run(["node","-e",code],cwd=ROOT,
           input=json.dumps(labels(3407).tolist()),text=True,capture_output=True,check=True).stdout)
    with (ROOT/"validation/browser_example.csv").open(encoding="utf-8-sig") as f:
        ref=[[int(v["step"]),v["mode"],v["split"],int(v["correct"]),int(v["n"])] for v in csv.DictReader(f)]
    assert len(rows)==208 and ref==rows
    print("All 208 classroom example rows match, including the swapped-template control.")


if __name__=="__main__":
    audit()
