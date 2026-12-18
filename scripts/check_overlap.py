#!/usr/bin/env python3
"""Duplicate / overlap audit for v1, v2, augmented_data and the news test set.

Checks (all text is normalised first: Unicode NFC, lower-case, every punctuation /
symbol / whitespace / control character and the danda marks replaced by a single
space, repeated spaces collapsed):

  1. pair level   : no (Sanskrit, Hindi) pair repeated inside a split or shared
                    between train / val / test of v1 and v2
  2. source level : no test sentence of >= 3 words has its Sanskrit side in train
  3. near-dup     : no test sentence of >= 3 words has a train neighbour with cosine
                    similarity >= 0.9 (TF-IDF, character 3-5-grams, sublinear tf,
                    vocabulary fitted on the training sentences)
  4. news test    : no exact Sanskrit / pair match and no similarity >= 0.8 against
                    augmented_data, v1 train, v2 train

Usage:  python scripts/check_overlap.py [--data-dir data]
Exit code 0 if every check passes, 1 otherwise.
"""
import argparse
import collections
import sys
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SPLITS = ("train", "val", "test")
NEAR_TEST_TRAIN = 0.9      # in-domain test vs train
NEAR_NEWS = 0.8            # news test vs training sources


def read_lines(path):
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def norm(s):
    s = unicodedata.normalize("NFC", s)
    s = "".join(" " if (unicodedata.category(c)[0] in "PZSC" or c in "।॥") else c for c in s)
    return " ".join(s.lower().split())


def load_pairs(sa_path, hi_path):
    sa, hi = read_lines(sa_path), read_lines(hi_path)
    assert len(sa) == len(hi), f"line counts differ: {sa_path} ({len(sa)}) vs {hi_path} ({len(hi)})"
    return list(zip(sa, hi))


def max_cosine(reference, queries):
    """Highest cosine similarity of each query to any reference sentence."""
    ref = sorted(set(reference))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32)
    R = vec.fit_transform(ref)
    Q = vec.transform(queries)
    best = np.zeros(len(queries))
    for i in range(0, len(queries), 300):
        best[i:i + 300] = (Q[i:i + 300] @ R.T).toarray().max(axis=1)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    d = Path(ap.parse_args().data_dir)
    ok = True

    def check(label, value, expected=0):
        nonlocal ok
        status = "PASS" if value == expected else "FAIL"
        ok &= value == expected
        print(f"  [{status}] {label}: {value}")

    # ---------------------------------------------------------------- v1 / v2
    for v in ("v1", "v2"):
        data = {sp: load_pairs(d / v / f"{sp}.sa", d / v / f"{sp}.hi") for sp in SPLITS}
        sizes = {sp: len(x) for sp, x in data.items()}
        print(f"\n== {v}: {sizes}")
        pairs = {sp: [(norm(a), norm(b)) for a, b in data[sp]] for sp in SPLITS}
        for sp in SPLITS:
            check(f"repeated pairs inside {sp}", len(pairs[sp]) - len(set(pairs[sp])))
        sets = {sp: set(pairs[sp]) for sp in SPLITS}
        check("pairs shared by train and val", len(sets["train"] & sets["val"]))
        check("pairs shared by train and test", len(sets["train"] & sets["test"]))
        check("pairs shared by val and test", len(sets["val"] & sets["test"]))

        train_src = {a for a, _ in pairs["train"]}
        test_src = [a for a, _ in pairs["test"]]
        multi = [i for i, (a, _) in enumerate(data["test"]) if len(a.split()) >= 3]
        check("test sentences (>=3 words) whose Sanskrit is in train",
              sum(test_src[i] in train_src for i in multi))
        short_shared = sum(1 for i, (a, _) in enumerate(data["test"])
                           if len(a.split()) < 3 and test_src[i] in train_src)
        print(f"  [INFO] test sentences of 1-2 words whose Sanskrit is in train "
              f"(reported, not an error): {short_shared} of {sizes['test']}")
        sim = max_cosine([a for a, _ in pairs["train"]], [test_src[i] for i in multi])
        check(f"test sentences (>=3 words) with train neighbour >= {NEAR_TEST_TRAIN}",
              int((sim >= NEAR_TEST_TRAIN).sum()))
        print(f"  [INFO] test sentences with neighbour in 0.8-0.9 (reported): "
              f"{int(((sim >= 0.8) & (sim < NEAR_TEST_TRAIN)).sum())}")

    # ------------------------------------------------------------- augmented
    aug = load_pairs(d / "augmented_data" / "news.san_Deva", d / "augmented_data" / "news.hin_Deva")
    ak = [(norm(a), norm(b)) for a, b in aug]
    print(f"\n== augmented_data: {len(aug)} pairs")
    check("repeated pairs", len(ak) - len(set(ak)))

    # ------------------------------------------------------------- news test
    news = load_pairs(d / "news_test" / "test.sa", d / "news_test" / "test.hi")
    nk = [(norm(a), norm(b)) for a, b in news]
    print(f"\n== news test: {len(news)} pairs")
    check("repeated pairs inside news test", len(nk) - len(set(nk)))
    refs = {"augmented_data": aug}
    for v in ("v1", "v2"):
        refs[f"{v} train"] = load_pairs(d / v / "train.sa", d / v / "train.hi")
    for name, ref in refs.items():
        rk = [(norm(a), norm(b)) for a, b in ref]
        rs = {a for a, _ in rk}
        check(f"exact Sanskrit matches vs {name}", sum(a in rs for a, _ in nk))
        check(f"exact pair matches vs {name}", len(set(nk) & set(rk)))
        sim = max_cosine([a for a, _ in rk], [a for a, _ in nk])
        check(f"sentences with similarity >= {NEAR_NEWS} vs {name}", int((sim >= NEAR_NEWS).sum()))
        print(f"  [INFO] max similarity vs {name}: {sim.max():.2f}")

    print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
