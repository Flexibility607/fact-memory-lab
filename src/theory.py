"""Recompute Tables 2, 5, 6 and 7 of Wang et al. (2026); standard library only."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from math import log2, floor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N, K = 5000, 10
FIELDS = ("rate", "seen", "coverage", "selective", "all", "structured", "context", "covered")


def rate(d, k=K):
    if k < 2 or not 0 <= d <= 1:
        raise ValueError("K >= 2 and 0 <= D <= 1 required")
    if d == 0:
        return log2(k)
    if d >= 1 - 1/k:
        return 0.
    return log2(k) + d * log2(d / (k - 1)) + (1-d) * log2(1-d)


def inv(r, k=K):
    if k < 2 or r < 0:
        raise ValueError("K >= 2 and r >= 0 required")
    if r >= log2(k):
        return 0.
    if not r:
        return 1 - 1/k
    lo, hi = 0., 1 - 1/k
    for _ in range(80):
        mid = (lo + hi) / 2
        if rate(mid, k) > r:
            lo = mid
        else:
            hi = mid
    return hi


def reference_point(m, b, c=1, n=N, k=K):
    if not 0 < m*c <= n or c < 1 or b < 0 or k < 2:
        raise ValueError("0 < cM <= N, c >= 1, B >= 0, K >= 2 required")
    guess = 1 - 1/k
    d = inv(b/m, k)
    full = lambda fraction: fraction*d + (1-fraction)*guess
    return dict(rate=b/m, seen=d, coverage=(1-m/n)*guess,
                selective=(1-min(m, floor(b/log2(k)))/n)*guess,
                all=full(m/n), structured=full(c*m/n), context=d, covered=c*m)


def comparison():
    with (ROOT/"data"/"paper.csv").open(encoding="utf-8") as src:
        for row in csv.DictReader(src):
            p = reference_point(*[int(row[f]) for f in ("M", "B", "c")])
            for name in FIELDS:
                if row[name] == "":
                    continue
                original = Decimal(row[name])
                calculated = Decimal(str(p[name]))
                rounded = calculated.quantize(original, rounding=ROUND_HALF_UP)
                yield {**{k:row[k] for k in ("table", "scenario", "M", "B", "c")},
                       "field":name, "reference":str(original),
                       "computed":format(p[name], ".14f"), "rounded":str(rounded),
                       "absolute_error":format(abs(calculated-original), ".14f"),
                       "matches":int(rounded == original)}


def run(out=ROOT/"results"):
    out.mkdir(exist_ok=True, parents=True)
    rows = list(comparison())
    with (out/"reproduction.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    errors = [r for r in rows if r["field"] not in ("covered", "rate")]
    print("Checked",len(rows),"cells,",len(errors),"error entries including repeated values.")
    print("Largest deviation before rounding:", max(float(x["absolute_error"]) for x in errors))
    unmatched = [r for r in rows if not r["matches"]]
    if unmatched:
        raise ValueError(unmatched)
    print("All compared cells match the published precision.")


if __name__ == "__main__":
    run()
