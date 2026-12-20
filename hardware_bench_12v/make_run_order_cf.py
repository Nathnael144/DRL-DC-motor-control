"""Generate run_order_CF.csv for the C-versus-F comparison.

6 rounds x 4 references x 2 controllers = 48 runs. In every round each reference is one block in which C and F
run consecutively. For every reference, C runs first in exactly 3 of the 6 rounds and F first in the other 3
(which rounds is drawn at random). The order of the four reference blocks is shuffled independently in each round.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

REFS = ["step", "ramp", "sine", "disturbed_step"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--out", default=str(Path(__file__).with_name("run_order_CF.csv")))
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    c_first = {ref: rng.permutation([True] * 3 + [False] * 3) for ref in REFS}
    rows, k = [], 0
    for rnd in range(6):
        for b, ref in enumerate(rng.permutation(REFS)):
            order = ["C", "F"] if c_first[ref][rnd] else ["F", "C"]
            for pos, arm in enumerate(order):
                k += 1
                rows.append(dict(run_id=f"Q{k:03d}", planned_order=k, round=rnd + 1, block_id=f"rd{rnd + 1}_{ref}",
                                 block_in_round=b + 1, reference=ref, position=pos + 1, controller=arm))
    for ref in REFS:
        first = [r["controller"] for r in rows if r["reference"] == ref and r["position"] == 1]
        assert first.count("C") == 3 and first.count("F") == 3, ref
    assert len(rows) == 48 and len({r["block_id"] for r in rows}) == 24
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}: 48 runs, 24 blocks, seed {a.seed}; C-first 3 / F-first 3 per reference verified")


if __name__ == "__main__":
    main()
