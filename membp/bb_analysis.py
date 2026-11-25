"""Stream matched shot outcomes and confidence intervals from packed predictions."""

import math
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from .bb_io import read
from .bb_memory import discard_pages
from .bb_predict import unpack
from .report import wilson, paired_bounds


def row_views(root, stem):
    ids = read(root / (stem + ".json"))
    mapped = np.load(root / (stem + ".npy"), mmap_mode="r")
    return {i: mapped[j] for j, i in enumerate(ids)}


def observable_labels(arr, s, e):
    return arr[s:e, -2].astype(np.uint32) | (arr[s:e, -1].astype(np.uint32) << 8)


def readout(root, split, outputs, primary=None, batch=4096):
    arr = np.load(root / (split + ".npy"), mmap_mode="r")
    interval = max(1, (64 << 20) // (batch * (arr.shape[1] + 8)))
    rows = []
    diffs = []
    for name, bits in outputs.items():
        n = len(bits)
        if not 0 < n <= len(arr):
            raise ValueError("Output length differs from labeled split")
        invalid = wrong = raw_wrong = steps = 0
        hist = {}
        for s in range(0, n, batch):
            e = min(n, s + batch)
            if s and (s // batch) % interval == 0:
                discard_pages(arr)
                discard_pages(bits)
            y = observable_labels(arr, s, e)
            ok, pred, it = unpack(bits[s:e])
            no = ok == 0
            err = (ok == 1) & (pred != y)
            invalid += int(no.sum())
            wrong += int(err.sum())
            raw_wrong += int((pred != y).sum())
            steps += int(it.sum())
            keys, ns = np.unique(it, return_counts=True)
            for key, nk in zip(keys, ns):
                hist[int(key)] = hist.get(int(key), 0) + int(nk)
        fail = invalid + wrong
        lo, hi = wilson(fail, n)

        def percentile(q):
            target = math.ceil(q * n)
            cum = 0
            for value, nk in sorted(hist.items()):
                cum += nk
                if cum >= target:
                    return value

        rows.append(
            dict(
                model=name,
                n=n,
                failed=fail,
                invalid=invalid,
                wrong_valid=wrong,
                fail_pct=100 * fail / n,
                invalid_pct=100 * invalid / n,
                wrong_valid_pct=100 * wrong / n,
                conditional_wrong_pct=100 * wrong / (n - invalid)
                if n > invalid
                else float("nan"),
                returned_observable_wrong_pct=100 * raw_wrong / n,
                lo95_pct=100 * lo,
                hi95_pct=100 * hi,
                mean_iter=steps / n,
                p50=percentile(0.50),
                p95=percentile(0.95),
                p99=percentile(0.99),
            )
        )
        if primary is None or name == primary:
            continue
        # All smaller reference cohorts are fixed prefixes of the same held-out split.
        left = outputs[primary]
        nn = min(n, len(left))
        bad = good = 0
        it_sum = it_sq = 0.0
        invalid_delta = 0
        for s in range(0, nn, batch):
            e = min(nn, s + batch)
            if s and (s // batch) % interval == 0:
                discard_pages(arr)
                discard_pages(bits)
            y = observable_labels(arr, s, e)
            if s and (s // batch) % interval == 0:
                discard_pages(left)
            o, p, t = unpack(left[s:e])
            u, q, v = unpack(bits[s:e])
            aa = (o == 0) | (p != y)
            bb = (u == 0) | (q != y)
            bad += int((aa & ~bb).sum())
            good += int((~aa & bb).sum())
            di = t.astype(np.float64) - v
            it_sum += di.sum()
            it_sq += di @ di
            invalid_delta += int((o == 0).sum()) - int((u == 0).sum())
        # Structurally identical model aliases have an identically zero paired difference.
        identical = left is bits or (
            left.shape == bits.shape and np.shares_memory(left, bits)
        )
        lo, hi, one = (0.0, 0.0, 0.0) if identical else paired_bounds(bad, good, nn)
        half = 1.9599639845 * np.sqrt(
            max(0, it_sq - it_sum**2 / nn) / max(1, nn - 1) / nn
        )
        diffs.append(
            dict(
                primary=primary,
                other=name,
                n=nn,
                primary_only=bad,
                other_only=good,
                delta_pp=100 * (bad - good) / nn,
                lo95_pp=lo * 100,
                hi95_pp=hi * 100,
                upper_one_sided95_pp=100 * one,
                delta_invalid_pp=100 * invalid_delta / nn,
                delta_iterations=it_sum / nn,
                iterations_lo=it_sum / nn - half,
                iterations_hi=it_sum / nn + half,
                p_mcnemar=binomtest(bad, bad + good, 0.5).pvalue if bad + good else 1.0,
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(diffs)
