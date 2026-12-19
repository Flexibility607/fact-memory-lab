"""Mathematical, split-isolation, model and archive checks."""
from pathlib import Path
import csv
import itertools
import json
import math
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from facts import *
from theory import comparison,rate,inv,reference_point
from identify import recode,choose
from train import PAIRS, make_model, inputs, torch
from load_sweep import dataset, LOADS
import torch.nn.functional as F

def read(name):
    with (ROOT/"results"/name).open(encoding="utf-8") as src:
        return list(csv.DictReader(src))


class RateTests(unittest.TestCase):
    def test_endpoints_and_binary(self):
        self.assertEqual(rate(0,2),1.0)
        self.assertEqual(inv(0,10),.9)
        self.assertEqual(inv(4,10),0.0)
        self.assertEqual(rate(.9),0)
        self.assertAlmostEqual(rate(.05,2),1+.05*math.log2(.05)+.95*math.log2(.95),places=13)
        self.assertAlmostEqual(rate(.05)*128,368.26046562550914,places=10)
        with self.assertRaises(ValueError):
            reference_point(501,160,10)
        with self.assertRaises(ValueError):
            inv(-1,10)

    def test_independent_inverse(self):
        # Independent symmetric channel parametrization p(correct)=z/(z+K-1).
        for k in [2,4,10,37]:
            previous=1.
            for r in np.linspace(.00001,math.log2(k)-1e-6,51):
                d=inv(r,k)
                z=(k-1)*(1-d)/d
                check=math.log2(k/(z+k-1))+(z/(z+k-1))*math.log2(z)
                self.assertAlmostEqual(check,r,places=11)
                self.assertLess(d,previous)
                previous=d

    def test_published_values(self):
        rows=list(comparison())
        self.assertEqual(len(rows),89)
        self.assertEqual(sum(r["matches"] for r in rows),89)
        self.assertEqual(len([r for r in rows if r["field"] not in ("rate","covered")]),62)
        self.assertAlmostEqual(reference_point(250,160,10)["structured"],.7157462987427283,12)
        self.assertAlmostEqual(reference_point(500,0,10)["structured"],.9)
        self.assertEqual(reference_point(500,3200,10)["structured"],0.)

    def test_structure_and_coverage(self):
        for m,b in itertools.product([1,25,100,250,500],[0,10,160,640,2560]):
            p=reference_point(m,b,10)
            self.assertAlmostEqual(p["all"]-p["structured"],9*m/5000*(.9-p["seen"]))
            self.assertLessEqual(p["structured"],p["all"]+1e-12)
            self.assertGreaterEqual(p["all"]+1e-12,p["coverage"])


class InputTests(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(sorted(j for fold in PAIRS for j in fold),list(FORMS))
        for held in PAIRS:
            modes=[design(m,held) for m in MODES]
            for i,n in enumerate([1024,256,1280]):
                self.assertEqual(modes[0][i][0].shape,(n,12))
                signatures=[]
                for ds in modes:
                    X,ids=ds[i]
                    self.assertTrue(np.array_equal(modes[0][i][1],ids))
                    signatures.append(set(map(tuple,X)))
                self.assertEqual(len(signatures[0]),n)
                self.assertEqual(signatures[0],signatures[1])
                self.assertEqual(signatures[1],signatures[2])
            for train,heldout,unseen in modes:
                self.assertEqual(set(train[1]),set(heldout[1]))
                self.assertFalse(set(unseen[1]) & set(train[1]))
                self.assertFalse(set(map(tuple,train[0])) & set(map(tuple,heldout[0])))
                self.assertTrue(np.all(np.unique(train[1],return_counts=True)[1]==8))

    def test_learn_from_training_only(self):
        (X,y),*_=sample(3407,"raw")
        idx=np.random.default_rng(2).permutation(len(y))
        a,h=choose(X[idx],y[idx])
        self.assertEqual(a,37)
        self.assertEqual(h[a],0.)
        self.assertGreater(np.sort(h)[1],0.)
        # A different injected coefficient must change the estimate.
        for k in [0,11,79,103,127]:
            x=recode(sample(3407,"aligned")[0][0],k)
            self.assertEqual(choose(x,y)[0],k)
        for group in read("identify.csv"):
            self.assertEqual(group["identical_to_oracle"],"1")
            self.assertGreater(float(group["second_entropy"]),0)

    def test_load_pairing(self):
        for q in LOADS:
            x,(ind,sh)=dataset(q,SEEDS[0])
            self.assertEqual(x.shape,(2*q,17))
            self.assertTrue(torch.equal(x[::2,:16],x[1::2,:16]))
            self.assertTrue(torch.equal(sh,ind[(torch.arange(q)//10)*10]))
            self.assertEqual(len(set(map(tuple,x.numpy()))),q*2)


class ModelTests(unittest.TestCase):
    def test_parameter_counts(self):
        for w in [4,16,48,96]:
            self.assertEqual(make_model("mlp",w,1)[1],23*w+10)
            self.assertEqual(make_model("att",w,1)[1],8*w*w+44*w+10)

    def test_last_query_optimization(self):
        for width in (4,10,24,64):
            n=17
            net,_=make_model("att",width,SEEDS[0])
            x=inputs("att","raw",HOLD)[0][0][:n]
            h=net.tok(x)+net.pos
            q,k,v=net.qkv(net.n1(h)).view(n,4,3,2,width//2).permute(2,0,3,1,4).unbind(0)
            full=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            h=h+net.proj(full.transpose(1,2).reshape(n,4,width))
            correct=net.read(net.n3(h+net.ff(net.n2(h))))[:,-1]
            torch.testing.assert_close(net(x),correct,rtol=1e-5,atol=2e-6)

    def test_averages(self):
        stored=json.loads((ROOT/"results"/"web-data.json").read_text(encoding="utf-8"))
        for key,points in stored["panels"].items():
            for p in points:
                for m in MODES:
                    for k,n in (("seen",1024),("held",256),("unseen",1280)):
                        avg,se,lo,hi,scores=p[m][k]
                        self.assertEqual(len(scores),20 if key.startswith("mlp") else 10)
                        self.assertAlmostEqual(avg,float(np.mean(scores)/n),places=8)
                        self.assertTrue(lo-1e-8<=avg<=hi+1e-8)

    def test_archived_results(self):
        summary=read("summary.csv")
        for arch,expected in [("mlp",(1482,263,1436)),("att",(20554,1250,20554))]:
            for mode,value in zip(MODES,expected):
                m=min(int(r["params"]) for r in summary if r["arch"]==arch and
                  r["mode"]==mode and r["step"]=="500" and r["split"]=="seen"
                  and float(r["mean"])>=.95)
                self.assertEqual(m,value)
        self.assertEqual(len(read("load.csv")),72)
        self.assertEqual(len(read("mlp.csv")),7440)
        self.assertEqual(len(read("att.csv")),720)
        self.assertEqual(len(read("folds.csv")),480)
        self.assertEqual(len(read("verify.csv")),1560)


if __name__=="__main__":
    unittest.main(verbosity=2)
