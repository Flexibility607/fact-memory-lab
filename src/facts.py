"""A paired finite-source experiment. All transforms work without labels."""
from __future__ import annotations

import numpy as np

K = 10
G = 128
FORMS = tuple(range(10))
HOLD = (3, 6)
TRAIN = tuple(j for j in FORMS if j not in HOLD)
MODES = ("raw", "aligned", "wrong")
SEEDS = (3407, 2025, 1337, 11, 23, 37, 59, 83, 101, 127, 173, 211,
         293, 353, 421, 503, 617, 743, 863, 997)


def even(g: int) -> int:
    """Append a parity bit, so XOR by another even word permutes the seen set."""
    return (g << 1) | (g.bit_count() & 1)


def mask(j: int, key=37) -> int:
    return even((key * j) % G)


def encode(entity: int, j: int, mode: str) -> int:
    """Return an integer encoding a 12-bit input: 8 address bits and 4 form bits."""
    raw = entity ^ mask(j)
    fix = {"raw": 0, "aligned": mask(j), "wrong": mask(j, 17)}[mode]
    return ((raw ^ fix) << 4) | j


def labels(seed: int):
    # Independent ten-way labels for all 256 possible IDs. The odd IDs are never fit.
    return np.random.default_rng(seed).integers(K, size=G * 2, dtype=np.int64)


def design(mode: str, forms=HOLD):
    """Rows match by entity and form in every condition, even after re-encoding."""
    def block(js, unseen=False):
        pairs = [(even(i) ^ int(unseen), j) for i in range(G) for j in js]
        codes = np.asarray([encode(e, j, mode) for e, j in pairs], np.int64)
        bits = (codes[:, None] >> np.arange(11, -1, -1)) & 1
        return np.ascontiguousarray(2 * bits - 1, dtype=np.float32), np.array(
            [e for e, j in pairs], np.int64)
    return (block([j for j in FORMS if j not in forms]), block(forms),
            block(FORMS, True))


def sample(seed: int, mode: str, forms=HOLD):
    y = labels(seed)
    return tuple((x, y[ids]) for x, ids in design(mode, forms))
