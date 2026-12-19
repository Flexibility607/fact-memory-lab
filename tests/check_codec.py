"""Validate the in-browser source coder using an independent NumPy nearest search."""
from pathlib import Path
import sys, subprocess, json, csv, math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import finite_code as fc

NODE=r"""
const b=require('./web/codec.js');
const seeds=[3407,3408,2025,1337];
const book=b.digits(65536*25,b.seedBook);
const samples=seeds.map(s=>{
 const t=b.trial(s),a={};
 for(const [k,v] of Object.entries(t))a[k]=v instanceof Uint8Array?Array.from(v):v;
 return a;
});
process.stdout.write(Buffer.from(book));
process.stdout.write(JSON.stringify({samples,mean:b.prediction()}));
"""
def audit():
    raw=subprocess.run(["node","-e",NODE],capture_output=True,cwd=ROOT,check=True).stdout
    book=np.frombuffer(raw[:65536*25],dtype=np.uint8).reshape(65536,25)
    parsed=json.loads(raw[65536*25:])
    assert abs(parsed["mean"]-fc.expected_d(25,16))<1e-14
    for i,row in enumerate(parsed["samples"]):
        y=np.array(row["y"],np.uint8)
        p=bytes(row["packet"])
        q=bytes(row["short"])
        assert len(p)==len(q)==20 and p==fc.encode(y,book) and q==fc.selective_encode(y)
        assert np.array_equal(fc.decode(p,book),row["decoded"])
        assert np.array_equal(fc.selective_decode(q),row["prefix"])
        assert np.count_nonzero(y!=row["decoded"])==row["err"]
        assert np.count_nonzero(y!=row["prefix"])==row["prefixErr"]
        if i==0:
            assert row["err"]==142 and row["prefixErr"]==181
        print("Example",i+1,p.hex(),row["prefixErr"],row["err"])
    for digit in [0,9]:
        src=np.full(250,digit,np.uint8)
        p=fc.selective_encode(src)
        assert len(p)==20 and np.array_equal(fc.selective_decode(p)[:48],src[:48])
    with (ROOT/"validation/codec_trials.csv").open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==400
    with (ROOT/"validation/codec_summary.csv").open(encoding="utf-8") as f:
        stats={r["scheme"]:r for r in csv.DictReader(f)}
    for field in ("first48","vq"):
        p=sum(int(r[field+"_wrong"]) for r in rows)/(len(rows)*250)
        assert abs(p-float(stats[field]["mean"]))<1e-12
        assert all(len(bytes.fromhex(r[field+"_hex"]))==20 for r in rows)
    assert all(len(r["answers"])==250 for r in rows)
    print("Code lengths, JS and Python encoders and decoders, 400 archived pairs, and analytical mean OK.")


if __name__=="__main__":audit()
