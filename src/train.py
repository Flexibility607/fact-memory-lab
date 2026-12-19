"""Deterministic CPU training. The three inputs differ only by known bijections.

From the package root, run python src/train.py --suite mlp --jobs 3.
All objectives use the training block only. No test-time choice of a checkpoint.
"""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from facts import K, MODES, SEEDS, HOLD, design, labels
from identify import recode, fitted_key

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

ROOT = Path(__file__).resolve().parents[1]
MLP_GRID = (4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 32, 40, 48, 56, 60,
            62, 64, 66, 68, 70, 72, 74, 76, 80, 88, 96, 112, 128)
ATT_GRID = (4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64)
PAIRS = (HOLD, (0, 9), (1, 8), (2, 7), (4, 5))
STEPS = (100, 250, 500, 1000)
FOCUS = (16, 96)
VERIFY_GRID = (10, 11, 12, 13, 60, 61, 62, 63, 64, 65, 66, 67, 68)
VERIFY_SEEDS = tuple(range(5001, 5041))


class TinyDecoder(nn.Module):
    """One pre-LN causal attention block on [ID_high, ID_low, form, READ]."""
    def __init__(self, d):
        super().__init__()
        self.tok = nn.Embedding(17, d)
        self.pos = nn.Parameter(torch.randn(4, d) * 0.2)
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.n3 = nn.LayerNorm(d)
        self.read = nn.Linear(d, K)

    def forward(self, x):
        # In a single causal layer, earlier positions never affect the loss
        # through their output states. Compute only the final query, exactly.
        h = self.tok(x) + self.pos
        n, length, d = h.shape
        qkv = self.qkv(self.n1(h)).reshape(n, length, 3, 2, d // 2)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        att = F.scaled_dot_product_attention(q[:, :, -1:, :], k, v, dropout_p=0.)
        h = h[:, -1, :] + self.proj(att.reshape(n, d))
        h = h + self.ff(self.n2(h))
        return self.read(self.n3(h))


def make_model(arch, width, seed):
    torch.manual_seed(seed)
    if arch == "mlp":
        model = nn.Sequential(nn.Linear(12, width), nn.ReLU(), nn.Linear(width, K))
        count = 23 * width + 10
    else:
        model = TinyDecoder(width)
        count = 8 * width**2 + 44 * width + 10
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
    return model, count


@lru_cache(maxsize=None)
def inputs(arch, mode, held, key=None):
    def block(x, ids):
        if mode == "aligned":
            x = recode(x, key)
        if arch == "att":
            # Recover integer tokens without providing the parity rule to the learner.
            nibbles = ((x.reshape(-1, 3, 4) > 0) @ np.array([8, 4, 2, 1], np.int64))
            x = np.column_stack((nibbles, np.full(len(x), 16, np.int64)))
        return torch.from_numpy(x), ids
    return tuple(block(x, ids) for x, ids in design("raw" if mode == "aligned" else mode, held))


def fingerprint(model):
    sha = hashlib.sha256()
    for p in model.parameters():
        sha.update(p.detach().contiguous().numpy().tobytes())
    return sha.hexdigest()[:16]


def run(job):
    arch, width, seed, mode, held, steps = job
    targets = labels(seed)
    key = fitted_key(seed, held) if mode == "aligned" else None
    samples = [(x, torch.from_numpy(targets[ids])) for x, ids in inputs(arch, mode, held, key)]
    x_train, y_train = samples[0]
    net, params = make_model(arch, width, seed)
    init_hash = fingerprint(net)
    lr = 0.03 if arch == "mlp" else 0.01
    optim = torch.optim.Adam(net.parameters(), lr=lr, foreach=False)
    results = []
    for it in range(1, max(steps)+1):
        optim.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x_train), y_train)
        loss.backward()
        optim.step()
        if it in steps:
            row = dict(arch=arch, width=width, params=params, seed=seed, mode=mode,
                       hold=",".join(map(str, held)), step=it, lr=lr, initial=init_hash,
                       labelhash=hashlib.sha256(targets.tobytes()).hexdigest()[:16])
            with torch.no_grad():
                for key, (x, y) in zip(("seen", "held", "unseen"), samples):
                    logits = net(x)
                    correct = int((logits.argmax(1) == y).sum())
                    ce = F.cross_entropy(logits, y).item() / np.log(2.0)
                    if not np.isfinite(ce):
                        raise ArithmeticError("Nonfinite loss")
                    row[key + "_n"] = len(y)
                    row[key + "_ok"] = correct
                    row[key + "_ce_bits"] = round(ce, 8)
            results.append(row)
    return results


def jobs(suite):
    if suite == "mlp":
        grid, seeds, arch, holds, modes, steps = MLP_GRID, SEEDS, "mlp", (HOLD,), MODES, STEPS
    elif suite == "folds":
        grid, seeds, arch, holds, modes, steps = FOCUS, SEEDS, "mlp", PAIRS[1:], MODES, (500,)
    elif suite == "att":
        grid, seeds, arch, holds, modes, steps = ATT_GRID, SEEDS[:10], "att", (HOLD,), MODES, (250, 500)
    elif suite == "verify":
        grid, seeds, arch, holds, modes, steps = VERIFY_GRID, VERIFY_SEEDS, "mlp", (HOLD,), MODES, (500,)
    elif suite == "pilot-t":
        grid, seeds, arch, holds, modes, steps = (4,8,12,16,24,32,48,64), (451019,), "att", (HOLD,), MODES[:2], (100,250,500)
    else:
        grid, seeds, arch, holds, modes, steps = FOCUS, SEEDS[:1], "mlp", (HOLD,), MODES, (500,)
    return [(arch, w, s, m, h, steps) for h in holds for w in grid
            for s in seeds for m in modes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("mlp","folds","att","smoke","verify","pilot-t"), default="smoke")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--only", choices=MODES)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out / (args.suite+".csv")
    work = jobs(args.suite)
    if args.only:
        work = [job for job in work if job[3] == args.only]
        target = target.with_name(args.suite + "-" + args.only + ".csv")
    t0 = time.monotonic()
    print(f"{args.suite}: {len(work)} fits, {args.jobs} workers, torch {torch.__version__}", flush=True)
    partial = target.with_suffix(".pending")
    with partial.open("w", newline="", encoding="utf-8") as file, ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, rows in enumerate(pool.map(run, work), 1):
            if i == 1:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            if i == len(work) or i % 30 == 0 or len(work) < 20:
                file.flush()
                r = rows[-1]
                print(f"{i:4}/{len(work)}  {time.monotonic()-t0:6.1f}s  {r['width']:3} {r['mode']:<7} "
                      + " ".join(f"{r[k+'_ok']/r[k+'_n']:.4f}" for k in ('seen','held','unseen')), flush=True)
    partial.replace(target)


if __name__ == "__main__":
    main()
