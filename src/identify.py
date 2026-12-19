"""Estimate the unknown ID coding rule using empirical conditional entropy.

The estimator only receives shuffled, raw training inputs and training labels.
No true identity, true rule, evaluation data or original row order is required.
"""
from __future__ import annotations
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from facts import G, K, HOLD, SEEDS, design, labels, mask

ROOT = Path(__file__).resolve().parents[1]
KEYS = np.arange(G, dtype=np.int64)
SUBS = np.asarray([[mask(j,a) for j in range(10)] for a in range(G)], dtype=np.int64)


def unpack(x):
    words = (x > 0) @ (1 << np.arange(11,-1,-1))
    return words >> 4, words & 15


def choose(x, y):
    """Minimize H_hat(Y|decoded ID) over the 128 possible rules."""
    u, j = unpack(x)
    if len(y) != len(u) or not len(u) or np.any(j >= 10) or np.any((y < 0) | (y >= K)):
        raise ValueError("Invalid training examples")
    decoded = u[None,:] ^ SUBS[:,j]
    code = ((KEYS[:,None] * 256 + decoded) * K + y[None,:]).ravel()
    n = np.bincount(code, minlength=G*256*K).reshape(G,256,K)
    # H(Y|g) = [sum n_g log n_g - sum n_gy log n_gy]/total
    v = np.arange(len(y)+1, dtype=float)
    xlogx = v * np.log2(np.maximum(1, v))
    scores = (xlogx[n.sum(2)].sum(1) - xlogx[n].sum((1,2))) / len(y)
    return int(np.argmin(scores)), scores


def recode(x, key):
    u, j = unpack(x)
    words = ((u ^ SUBS[key,j]) << 4) | j
    bits = (words[:,None] >> np.arange(11,-1,-1)) & 1
    return np.ascontiguousarray(2*bits-1, dtype=np.float32)


@lru_cache(maxsize=None)
def fitted_key(seed, held=HOLD):
    x, ids = design("raw", held)[0]
    perm = np.random.default_rng(100000 + seed).permutation(len(ids))
    return choose(x[perm], labels(seed)[ids][perm])[0]


def run(out=ROOT/"results"):
    from train import PAIRS
    out.mkdir(exist_ok=True, parents=True)
    summary = []
    for held in PAIRS:
        raw = design("raw", held)
        truth = design("aligned", held)
        x, ids = raw[0]
        for seed in SEEDS:
            perm = np.random.default_rng(100000 + seed).permutation(len(ids))
            key, score = choose(x[perm], labels(seed)[ids][perm])
            # Only now check equality to the oracle. This includes every held-out query.
            exact = all(np.array_equal(recode(a[0], key), b[0]) for a,b in zip(raw, truth))
            second = np.argsort(score, kind="stable")[1]
            summary.append(dict(seed=seed, hold=",".join(map(str,held)), fitted_key=key,
                 min_entropy=round(float(score[key]),9), raw_entropy=round(float(score[0]),9),
                 wrong_entropy=round(float(score[17]),9), second_key=second,
                 second_entropy=round(float(score[second]),9), identical_to_oracle=int(exact)))
    with (out/"identify.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    print("Recovered all inputs:", sum(t['identical_to_oracle'] for t in summary),"/",len(summary))
    print("Minimum runner-up entropy:",min(t["second_entropy"] for t in summary))


if __name__ == "__main__":
    run()
