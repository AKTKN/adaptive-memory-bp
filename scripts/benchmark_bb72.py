#!/usr/bin/env python3
"""Compare native throughput at fixed policy on the same shot prefix."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from membp.bb_io import config, cpus, native, batches, read
from membp.native import Policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/bb72.yaml")
    parser.add_argument("--run", type=Path, default=Path("results/bb72"))
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--cpus", type=int, nargs="+", default=[1, 4, 9])
    args = parser.parse_args()
    cfg = config(args.config)
    n = min(args.shots, cfg["shots"]["test"])
    if min(n, args.repetitions, *args.cpus) < 1:
        raise ValueError("Positive sizes required")
    freeze = read(args.run / "freeze.json")
    i = freeze["families"][freeze["primary"]]
    policy = Policy(**read(args.run / "bank.json")[i])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "threads",
            "shots",
            "repetitions",
            "median_seconds",
            "shots_per_second",
            "decision_sha256",
        ]
    )
    signature = None
    for count in sorted(set(args.cpus)):
        os.environ["BB_CPUS"] = str(count)
        if cpus(cfg) != count:
            raise ValueError("Not enough allocated CPUs")
        decoder = native(cfg, args.run)
        x = next(batches(args.run, "test", 32, 32))[1]
        decoder.run(x, policy)
        times = []
        for _ in range(args.repetitions):
            digest = hashlib.sha256()
            start = time.perf_counter()
            for _, x, _ in batches(args.run, "test", cfg["runtime"]["batch"], n):
                digest.update(np.ascontiguousarray(decoder.run(x, policy), dtype="<i4"))
            times.append(time.perf_counter() - start)
            if signature is not None and signature != digest.hexdigest():
                raise ArithmeticError("Decision changed with parallel execution")
            signature = digest.hexdigest()
        sec = statistics.median(times)
        writer.writerow([count, n, args.repetitions, sec, n / sec, signature])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
