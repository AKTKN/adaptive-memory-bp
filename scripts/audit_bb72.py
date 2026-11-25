#!/usr/bin/env python3
"""Recompute stored test counts from independent 12-bit comparisons, without decoders."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read(path):
    return json.loads(path.read_text())


def mapped(root, stem):
    ids = read(root / (stem + ".json"))
    matrix = np.load(root / (stem + ".npy"), mmap_mode="r")
    return dict(zip(ids, matrix))


def verify_samples(root):
    for split in ("train", "validation", "test"):
        path = root / (split + ".npy")
        if path.exists():
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != read(root / (split + ".json"))["sha256"]:
                raise ValueError(f"Sample digest mismatch {path}")


def check(root, table, outputs, split="test"):
    observed = np.load(root / (split + ".npy"), mmap_mode="r")
    rows = pd.read_csv(root / table)
    for row in rows.itertuples():
        packed = outputs[row.model]
        n = int(row.n)
        if len(packed) < n or n > len(observed):
            raise ValueError("Wrong cohort length")
        invalid = wrong = steps = 0
        for s in range(0, n, 4096):
            end = min(n, s + 4096)
            labels = np.unpackbits(observed[s:end, -2:], axis=1, bitorder="little")[
                :, :12
            ]
            pred_bits = (packed[s:end, None] >> np.arange(12, dtype=np.uint32)) & 1
            valid = (packed[s:end] & 4096) != 0
            invalid += np.count_nonzero(~valid)
            wrong += np.count_nonzero(valid & np.any(labels != pred_bits, axis=1))
            steps += int(np.sum(packed[s:end] // 8192, dtype=np.uint64))
        if (invalid + wrong, invalid, wrong) != (
            row.failed,
            row.invalid,
            row.wrong_valid,
        ):
            raise ValueError(f"Outcome mismatch for {table} {row.model}")
        if not np.isclose(steps / n, row.mean_iter, rtol=0, atol=1e-9):
            raise ValueError(f"Iteration mismatch for {table} {row.model}")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=Path("results/bb72"))
    root = parser.parse_args().run
    f = read(root / "freeze.json")
    models = mapped(root, "test_models")
    outputs = {name: models[i] for name, i in f["families"].items()}
    outputs.update({"N" + n: models[i] for n, i in f["curves"][f["primary"]].items()})
    outputs.update(
        {
            p.name.split(".")[0]: np.load(p, mmap_mode="r")
            for p in root.glob("*.test.npy")
        }
    )
    verify_samples(root)
    k = check(root, "test_metrics.csv", outputs)
    if (root / "wills_capped_test.csv").exists():
        k += check(root, "wills_capped_test.csv", outputs)
    if (root / "full_budget_matched_metrics.csv").exists():
        k += check(root, "full_budget_matched_metrics.csv", outputs)
    joint = root / "supplement/z_joint"
    if (joint / "metrics.csv").exists():
        v = mapped(joint, "test_models")
        jout = {name: v[i] for name, i in f["families"].items()}
        fit = root / "supplement/z_joint_fit"
        if (fit / "freeze.json").exists():
            verify_samples(fit)
            jout["joint_refit"] = v[read(fit / "freeze.json")["policy"]]
        if (joint / "joint_feedback_ablation.npy").exists():
            jout["joint_w0"] = mapped(joint, "joint_feedback_ablation")[0]
        jout.update(
            {
                p.name.split(".")[0]: np.load(p, mmap_mode="r")
                for p in joint.glob("*.test.npy")
            }
        )
        verify_samples(joint)
        k += check(joint, "metrics.csv", jout)
        k += check(joint, "full_budget_matched_metrics.csv", jout)
    tempo = root / "supplement/tempo_x"
    if (tempo / "metrics.csv").exists():
        verify_samples(tempo)
        k += check(
            tempo,
            "metrics.csv",
            {
                p.name.split(".")[0]: np.load(p, mmap_mode="r")
                for p in tempo.glob("*.test.npy")
            },
        )
    print(json.dumps({"test_metric_rows_verified": k, "dataset_sha256": "verified"}))


if __name__ == "__main__":
    main()
