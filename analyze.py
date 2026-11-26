"""Extra statistics from the saved per-image results (numpy only).

Usage: python analyze.py results/surfree_results.json
"""
import json
import sys

import numpy as np

CP = list(range(50, 5001, 50))  # query checkpoints used by harness.py
path = sys.argv[1] if len(sys.argv) > 1 else "results/surfree_results.json"
res = json.load(open(path))


def col(k, c):
    j = CP.index(c)
    return np.array([np.inf if r[k][j] is None else r[k][j] for r in res.values()])


rng = np.random.default_rng(0)
print(f"Images: {len(res)} (distinct classes: {len({r['label'] for r in res.values()})})\n")

print("Per-budget comparison (SurFree vs HopSkipJump)")
print("| Queries | SurFree median | HSJA median | HSJA/SurFree (95% bootstrap CI) | SurFree smaller on |")
print("|---|---|---|---|---|")
for c in [500, 1000, 5000]:
    s, h = col("surfree", c), col("hsja", c)
    ok = np.isfinite(s) & np.isfinite(h)
    sv, hv = s[ok], h[ok]
    idx = rng.integers(0, ok.sum(), (5000, ok.sum()))
    ratio = np.median(hv[idx], axis=1) / np.median(sv[idx], axis=1)
    print(
        f"| {c} | {np.median(s):.2f} | {np.median(h):.2f} | {np.median(hv) / np.median(sv):.2f} "
        f"({np.percentile(ratio, 2.5):.2f} to {np.percentile(ratio, 97.5):.2f}) | {(sv < hv).mean() * 100:.0f}% of images |"
    )

print("\nShare of images below an L2 threshold (compare with Table 2 of the SurFree paper)")
for c in [500, 1000]:
    for dt in [5, 10]:
        print(f"  K={c}, L2<={dt}: SurFree {np.mean(col('surfree', c) <= dt):.2f}, HSJA {np.mean(col('hsja', c) <= dt):.2f}")

print("\nImages where no adversarial example was found by 5000 queries")
for k in ["surfree", "hsja"]:
    bad = [i for i, r in res.items() if r[k][CP.index(5000)] is None]
    print(f"  {k}: {bad if bad else 'none'}")

h5 = np.median(col("hsja", 5000))
reach = next((c for c in CP if np.median(col("surfree", c)) <= h5), None)
print(f"\nHSJA median at 5000 queries = {h5:.2f}; SurFree's median first reaches it at {reach} queries")
print(f"Median L2 at 50 queries (starting point): SurFree {np.median(col('surfree', 50)):.1f}, HSJA {np.median(col('hsja', 50)):.1f}")
