"""Small-network comparison using the load grid of Table 16, not LoRA weights.

Everything except the dependence structure of the targets is fixed inside a
pair. We encode two templates with one switch. A shared group of size ten has
one answer. The final group may be shorter. No natural-language prompts used.
"""
from __future__ import annotations
import argparse
import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from train import ROOT, SEEDS, K, torch, nn, F, np, fingerprint

LOADS = (512, 2048, 8192, 28672)
WIDTH, STEPS = 96, 500


def dataset(q, seed):
    """Use the same 2q x 17 input in each pair; random 12-bit addresses."""
    rng = np.random.default_rng(seed)
    address = rng.permutation(4096)
    group = np.arange(q) // 10
    form = np.arange(q) % 10
    queries = (address[group] << 4) | form
    codes = ((queries[:, None] << 1) | np.arange(2)).reshape(-1)
    bits = (codes[:, None] >> np.arange(16, -1, -1)) & 1
    x = torch.tensor(2 * bits - 1, dtype=torch.float32)
    independent = rng.integers(K, size=q, dtype=np.int64)
    shared = independent[10*group]
    return x, [torch.from_numpy(y.copy()) for y in (independent, shared)]


def run(job):
    q, seed = job
    x, targets = dataset(q, seed)
    rows = []
    for mode, y in zip(("independent", "shared"), targets):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(17, WIDTH), nn.ReLU(), nn.Linear(WIDTH, K))
        count = sum(p.numel() for p in net.parameters())
        init = fingerprint(net)
        assert count == WIDTH * 28 + 10
        opt = torch.optim.Adam(net.parameters(), lr=0.03, foreach=False)
        both = y.repeat_interleave(2)
        for step in range(1, STEPS+1):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x), both)
            loss.backward()
            opt.step()
            if step in (100, 250, 500):
                with torch.no_grad():
                    pred = net(x).argmax(1)
                    rows.append(dict(queries=q, seed=seed, mode=mode,
                        facts=q if mode == "independent" else math.ceil(q/10),
                        params=count, initial=init, step=step,
                        direct_errors=int((pred[0::2]!=y).sum()),
                        template2_errors=int((pred[1::2]!=y).sum())))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    work = [(q, s) for q in LOADS for s in SEEDS[:3]]
    t0 = time.monotonic()
    target = args.out/"load.csv"
    pending = target.with_suffix(".pending")
    with pending.open("w", newline="", encoding="utf-8") as fp, ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, rows in enumerate(pool.map(run, work), 1):
            if i == 1:
                writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            fp.flush()
            print(f"{i:2} of {len(work)}; elapsed {time.monotonic()-t0:.1f}s; Q={rows[0]['queries']}",
                  [(r["mode"], round(r["direct_errors"]/r["queries"], 5)) for r in rows if r['step']==STEPS],
                  flush=True)
    pending.replace(target)


if __name__ == "__main__":
    main()
