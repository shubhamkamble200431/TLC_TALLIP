"""Length statistics (whitespace words) per dataset/split, Sanskrit and Hindi side.
Usage: python scripts/dataset_stats.py [--data-dir data] [--out dataset_stats.tsv]
"""
import argparse, csv, os
import numpy as np

def rd(p):
    x = open(p, encoding="utf-8").read().split("\n")
    if x and x[-1] == "": x.pop()
    return x

ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="data"); ap.add_argument("--out", default="dataset_stats.tsv")
a = ap.parse_args(); D = a.data_dir
sets = []
for v in ("v1", "v2"):
    for sp in ("train", "val", "test"):
        sets.append((f"{v.upper()} {sp}", f"{D}/{v}/{sp}.sa", f"{D}/{v}/{sp}.hi"))
for sp in ("train", "val", "test"):
    sets.append((f"Aug {sp}", f"{D}/augmented_data/split/{sp}.sa", f"{D}/augmented_data/split/{sp}.hi"))
sets.append(("Aug all", f"{D}/augmented_data/news.san_Deva", f"{D}/augmented_data/news.hin_Deva"))
sets.append(("News test", f"{D}/news_test/test.sa", f"{D}/news_test/test.hi"))
hdr = ["dataset", "side", "sentences", "min", "max", "mean", "median", "std", "p5", "p95", "total_words", "vocab", "mean_chars"]
rows = []
for name, sa, hi in sets:
    for side, p in (("Sanskrit", sa), ("Hindi", hi)):
        L = rd(p); w = np.array([len(s.split()) for s in L]); ch = np.array([len(s) for s in L])
        vocab = len({t for s in L for t in s.split()})
        rows.append([name, side, len(L), int(w.min()), int(w.max()), round(float(w.mean()), 2), float(np.median(w)),
                     round(float(w.std(ddof=1)), 2), float(np.percentile(w, 5)), float(np.percentile(w, 95)),
                     int(w.sum()), vocab, round(float(ch.mean()), 1)])
with open(a.out, "w", encoding="utf-8-sig", newline="") as fh:
    t = csv.writer(fh, delimiter="\t"); t.writerow(hdr); t.writerows(rows)
fmt = "{:<10}{:<9}{:>8}{:>5}{:>5}{:>8}{:>8}{:>8}{:>5}{:>5}{:>10}{:>8}{:>9}"
print(fmt.format(*hdr))
for r in rows: print(fmt.format(*[f"{x:,}" if isinstance(x, int) and x > 9999 else x for x in r]))
