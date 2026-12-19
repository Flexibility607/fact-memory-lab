"""An implementable 160-bit source code at the paper's M=250, B=160, c=10.

The shared random codebook is fixed independently of all messages. We send
10 unsigned 16-bit indices, not the 250 symbols. The competitor sends a
single unsigned 160-bit integer for the first 48 decimal digits. To estimate
uncertainty we cluster the repeated messages for each independently drawn book.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import math
import numpy as np
from theory import inv

N,K,M,B,C=5000,10,250,160,10
Q=C*M/N
BLOCK,INDEX=25,16
L=math.floor(B/math.log2(K))
BOOKS,REPEATS,SEED=100,4,20261218
ROOT=Path(__file__).resolve().parents[1]


def expected_d(n,b,k=10):
    """Mean normalized nearest Hamming distance for 2**b i.i.d. k-ary words."""
    q=k**n
    count=0
    tails=[]
    for i in range(n):
        count+=math.comb(n,i)*(k-1)**i
        cdf=count/q
        tails.append(math.exp((1<<b)*math.log1p(-cdf)) if cdf<1 else 0.)
    return math.fsum(tails)/n


def selective_encode(y):
    assert K==10 and all(0<=int(i)<K for i in y)
    return int(''.join(str(int(i)) for i in y[:L])).to_bytes(B//8,"big")


def selective_decode(payload):
    assert len(payload)*8==B
    value=int.from_bytes(payload,'big')
    assert value<K**L
    return np.array([int(c) for c in str(value).zfill(L)]+[0]*(M-L),np.uint8)


def encode(y,book):
    assert y.shape==(M,) and book.shape==(1<<INDEX,BLOCK)
    indices=[int(np.count_nonzero(book!=block,axis=1).argmin()) for block in y.reshape(-1,BLOCK)]
    return np.array(indices,dtype=">u2").tobytes()


def decode(payload,book):
    assert len(payload)*8==B
    return book[np.frombuffer(payload,dtype=">u2")].reshape(-1)


def risk(d):
    return Q*d+(1-Q)*(1-1/K)


def trial(block_id):
    rb,ry=(np.random.default_rng(s) for s in np.random.SeedSequence([SEED,block_id]).spawn(2))
    codebook=rb.integers(0,K,size=(1<<INDEX,BLOCK),dtype=np.uint8)
    rows=[]
    for r in range(REPEATS):
        y=ry.integers(0,K,size=M,dtype=np.uint8)
        a,b=selective_encode(y),encode(y,codebook)
        z,t=selective_decode(a),decode(b,codebook)
        assert len(a)==len(b)==B//8 and np.array_equal(z[:L],y[:L])
        rows.append(dict(book=block_id,rep=r,answers=''.join(str(int(d)) for d in y),
            first48_hex=a.hex(),vq_hex=b.hex(),first48_wrong=int(np.count_nonzero(z!=y)),
            vq_wrong=int(np.count_nonzero(t!=y))))
    return rows


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out,jobs):
    assert K**L<=2**B<K**(L+1)
    assert M%BLOCK==0 and M//BLOCK*INDEX==B
    assert math.isclose(expected_d(1,1),.9**2,abs_tol=1e-14)
    assert math.isclose(expected_d(25,0),.9,abs_tol=1e-14)
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows=[r for block in pool.map(trial,range(BOOKS)) for r in block]
    write(out/"codec_trials.csv",rows)
    def collect(field):
        return np.array([r[field]/M for r in rows]).reshape(BOOKS,REPEATS).mean(axis=1)
    a,b=collect("first48_wrong"),collect("vq_wrong")
    def summary(key,vec,expected):
        avg=float(np.mean(vec))
        se=float(np.std(vec,ddof=1)/math.sqrt(BOOKS))
        return dict(scheme=key,books=BOOKS,trials=BOOKS*REPEATS,bits=B,expected=round(expected,10),
          mean=round(avg,10),se=round(se,10),low=round(avg-1.96*se,10),high=round(avg+1.96*se,10),
          all_mean=round(Q*avg+(0 if key=="paired_drop" else (1-Q)*(1-1/K)),10))
    d0=(M-L)/M*(1-1/K)
    d1=expected_d(BLOCK,INDEX)
    summary_rows=[summary("first48",a,d0),summary("vq",b,d1),summary("paired_drop",a-b,d0-d1)]
    write(out/"codec_summary.csv",summary_rows)
    exact=[]
    for n in (25,50,125,250):
        bits=n*B//M
        pred=expected_d(n,bits)
        assert n*B==M*bits and pred>inv(B/M)
        exact.append(dict(block=n,bits=bits,blocks=M//n,seen=round(pred,12),
                          all_risk=round(risk(pred),12),rd_bound=round(inv(B/M),12)))
    write(out/"codec_lengths.csv",exact)
    print("Source coding, 400 pairs, actual 20-byte payloads. D, SE and normal-approximation limits by book:")
    for row in summary_rows:print(row)
    for row in exact: print(row)
    assert all(abs(row["mean"]-row["expected"])<5*row["se"] for row in summary_rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=ROOT/"rebuilt"/"control")
    cli.add_argument("--jobs",type=int,default=3)
    args=cli.parse_args()
    run(args.out,args.jobs)
