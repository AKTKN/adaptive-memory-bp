"""Shared-policy training with common training-prefix screening and streaming counts."""

from collections import defaultdict
import numpy as np
from .native import Policy
from .bb_io import dump, read, batches, native

LOCAL = ("smooth4", "smooth9", "add4_additive", "add9_additive", "instant9")


def bank(cfg):
    rng = np.random.default_rng(cfg["seeds"]["search"])
    out = []

    def add(f, g, b=0.0, eta=1.0, w=()):
        out.append(
            Policy(
                f"{f}_{len(out):03}",
                f,
                float(g),
                float(b),
                float(eta),
                tuple(map(float, w)),
            )
        )

    add("bp", 0)
    for g in (
        -0.15,
        -0.05,
        0,
        0.035,
        0.065,
        0.1,
        0.125,
        0.16,
        0.2,
        0.25,
        0.32,
        0.45,
        0.6,
    ):
        add("fixed", g)
    for g in (0.1, 0.25, 0.45):
        for tgt in (-0.08, 0.05, 0.15, 0.35):
            for eta in (0.10, 0.45):
                add("time", g, tgt - g, eta)
    for f in LOCAL:
        dim = 4 if "4" in f else 9
        for i in range(cfg["search"]["per_family"]):
            w = np.zeros(dim)
            direct = "add" in f
            if i < 16:
                g = (0.05, 0.1, 0.15, 0.25)[i // 4]
                b = -0.025 if direct else 0.0
                w[3] = (-0.18, 0.05, 0.15, 0.35)[i % 4]
                if dim == 9:
                    w[4] = (-0.2, 0, 0.12, -0.1)[(i // 2) % 4]
                eta = (0.25, 0.60)[i % 2]
                if i == 0:
                    g = 0.1
                    b = 0.0
                    w[:] = 0
            else:
                g = rng.uniform(-0.02, 0.3)
                b = rng.uniform(-0.07, 0.06)
                eta = rng.uniform(0.15, 0.85)
                w = rng.normal(
                    0, ([0.055, 0.055, 0.10, 0.25, 0.15, 0.05, 0.07, 0.07, 0.18][:dim])
                )
                w[3] += 0.09
            if direct or f == "instant9":
                eta = 1.0
            add(f, g, b, eta, w)
    return out


def counts(out, y):
    valid = out[:, 0].astype(bool)
    return np.column_stack(
        (~valid | (out[:, 1] != y), ~valid, valid & (out[:, 1] != y), out[:, 2])
    ).astype(np.int64)


def subset_counts(s, values, n, sizes, screen, reps):
    ids = np.arange(s, s + len(values), dtype=np.int64)
    out = np.zeros((reps, len(sizes), 4), np.int64)
    # All reorderings share the screening prefix. After it they take nested,
    # cyclically shifted pieces of the independent post-screen sequence.
    for rep in range(reps):
        if rep == 0:
            ranks = ids
        else:
            ranks = ids.copy()
            tail = ranks >= screen
            if n > screen:
                ranks[tail] = screen + (
                    ranks[tail] - screen + rep * (n - screen) // reps
                ) % (n - screen)
            ranks[~tail] = (ranks[~tail] + rep * screen // reps) % screen
        for j, size in enumerate(sizes):
            keep = ranks < size
            if keep.all():
                out[rep, j] = values.sum(0)
            elif keep.any():
                out[rep, j] = values[keep].sum(0)
    return out


def fit(cfg, root):
    decoder = native(cfg, root)
    models = bank(cfg)
    paths = root / "bank.json"
    dictionaries = [dict(m.config(), weights=list(m.weights)) for m in models]
    if paths.exists() and read(paths) != dictionaries:
        raise ValueError("Candidate bank changed; select a new run directory")
    dump(paths, dictionaries)
    sizes = cfg["train_sizes"]
    n = sizes[-1]
    screen = cfg["search"]["screen_shots"]
    small = [v for v in sizes if v <= screen]
    reps = cfg["search"]["subset_orders"]
    rt = cfg["runtime"]
    families = defaultdict(list)
    for i, p in enumerate(models):
        families[p.family].append(i)
    for stage, indices, limit, sz in (
        ("screen", list(range(len(models))), screen, small),
        ("large", None, n, sizes),
    ):
        if indices is None:
            idx = small.index(screen)
            indices = [
                i
                for family in families
                for i in sorted(
                    families[family],
                    key=lambda k: (
                        screened[str(k)][0][idx][0],
                        screened[str(k)][0][idx][3],
                        k,
                    ),
                )[: cfg["search"]["finalists"]]
            ]
            dump(root / "shortlist.json", indices)
        file = root / (stage + "_counts.json")
        table = read(file) if file.exists() else {}
        part = root / (stage + "_partial.json")
        for k in indices:
            if str(k) in table:
                continue
            saved = read(part) if part.exists() else {}
            start = 0
            total = np.zeros((reps, len(sz), 4), np.int64)
            if saved.get("id") == k:
                start = saved["next"]
                total = np.asarray(saved["counts"], dtype=np.int64)
            for ix, (s, x, y) in enumerate(
                batches(root, "train", rt["batch"], limit, start)
            ):
                outs = decoder.run(x, models[k])
                total += subset_counts(s, counts(outs, y), n, sz, screen, reps)
                if (ix + 1) % rt["checkpoint_batches"] == 0:
                    dump(part, dict(id=k, next=s + len(x), counts=total.tolist()))
            table[str(k)] = total.tolist()
            dump(file, table)
            if part.exists():
                part.unlink()
            if stage == "large" or len(table) % 32 == 0:
                print(
                    stage, len(table), "/", len(indices), models[k].family, flush=True
                )
        if stage == "screen":
            screened = table
        else:
            large = table
    selections = []
    for rep in range(reps):
        for j, size in enumerate(sizes):
            table, offset = (
                (screened, small.index(size)) if size <= screen else (large, j)
            )
            for fam, ids in families.items():
                eligible = [k for k in ids if str(k) in table]
                i = min(
                    eligible,
                    key=lambda k: (
                        table[str(k)][rep][offset][0],
                        table[str(k)][rep][offset][3],
                        k,
                    ),
                )
                selections.append(
                    dict(
                        rep=rep,
                        n=size,
                        family=fam,
                        policy=i,
                        counts=table[str(i)][rep][offset],
                    )
                )
    dump(root / "selections.json", selections)
