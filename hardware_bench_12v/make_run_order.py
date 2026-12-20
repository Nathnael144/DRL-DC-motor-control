"""Generate run_order.csv for the protocol design (section 2, "Counted trials").

5 rounds x 4 references x 5 controllers = 100 scored runs.
* A block = one reference, controllers A-E once each.
* For each reference, the 5 blocks form a Latin square: across the 5 rounds every controller
  occupies every within-block position exactly once.
* The order of the four reference blocks is shuffled independently in each round.
Use the supervisor's CSV instead if one is supplied (same columns).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ARMS = ["A", "B", "C", "D", "E"]
REFS = ["step", "ramp", "sine", "disturbed_step"]


def latin_square(rng):
    n = len(ARMS)
    base = [[(r + c) % n for c in range(n)] for r in range(n)]          # cyclic square
    rows, cols, syms = rng.permutation(n), rng.permutation(n), rng.permutation(n)
    return [[ARMS[syms[base[rows[r]][cols[c]]]] for c in range(n)] for r in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=20261205)
    p.add_argument("--out", default=str(Path(__file__).with_name("run_order.csv")))
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    squares = {ref: latin_square(rng) for ref in REFS}
    rows, k = [], 0
    for rnd in range(5):
        for b, ref in enumerate(rng.permutation(REFS)):
            for pos, arm in enumerate(squares[ref][rnd]):
                k += 1
                rows.append(dict(run_id=f"R{k:03d}", planned_order=k, round=rnd + 1,
                                 block_id=f"rd{rnd + 1}_{ref}", block_in_round=b + 1,
                                 reference=ref, position=pos + 1, controller=arm))
    # design checks
    for ref in REFS:
        for arm in ARMS:
            pos = sorted(r["position"] for r in rows if r["reference"] == ref and r["controller"] == arm)
            assert pos == [1, 2, 3, 4, 5], (ref, arm, pos)
    assert len(rows) == 100 and len({r["block_id"] for r in rows}) == 20
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} runs, 20 blocks, seed {a.seed}; position balance verified")


if __name__ == "__main__":
    main()
