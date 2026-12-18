"""Rebuild Table 2 (split x source x bucket) from the files and verify V2 = V1 + Aug per split.

Buckets (whitespace words): B1 1-5, B2 6-10, B3 11-15, B4 16-20, B5 21+.
Usage: python scripts/table2_counts.py [--data-dir data]
"""
import argparse, collections, os, sys

def rd(p):
    x = open(p, encoding="utf-8").read().split("\n")
    if x and x[-1] == "": x.pop()
    return x
def load(d, sp, ext):
    return list(zip(rd(os.path.join(d, f"{sp}.{ext[0]}")), rd(os.path.join(d, f"{sp}.{ext[1]}"))))
bk = lambda n: min(5, max(1, (n + 4) // 5))
def counts(rows):
    c = [0] * 5
    for s, _ in rows: c[bk(len(s.split())) - 1] += 1
    return c

ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="data"); a = ap.parse_args()
SP = ("train", "val", "test"); ok = True; grand = [0] * 5; total = 0
print(f"{'Split':<11}{'Source':<6}" + "".join(f"{'B'+str(i):>8}" for i in range(1, 6)) + f"{'Total':>9}")
for sp in SP:
    v1 = load(os.path.join(a.data_dir, "v1"), sp, ("sa", "hi"))
    v2 = load(os.path.join(a.data_dir, "v2"), sp, ("sa", "hi"))
    au = load(os.path.join(a.data_dir, "augmented_data", "split"), sp, ("sa", "hi"))
    same = collections.Counter(v1) + collections.Counter(au) == collections.Counter(v2)
    ok &= same
    for name, rows in (("V1", v1), ("Aug.", au), ("V2", v2)):
        c = counts(rows); print(f"{sp if name=='V1' else '':<11}{name:<6}" + "".join(f"{x:>8,}" for x in c) + f"{len(rows):>9,}")
    for i, x in enumerate(counts(v2)): grand[i] += x
    total += len(v2)
    print(f"{'':<11}V2 == V1 + Aug (as multisets of pairs): {same}")
print(f"{'Grand total':<17}" + "".join(f"{x:>8,}" for x in grand) + f"{total:>9,}")
sys.exit(0 if ok else 1)
