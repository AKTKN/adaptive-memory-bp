"""Bounded-memory generation, read-only packed arrays, single-writer atomic checkpoints."""

import contextlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import fcntl
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
from scipy import sparse
import yaml
from .bb_graph import circuit_for, graph, sha256


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text())


def cpus(cfg):
    affinity = len(os.sched_getaffinity(0))
    for key in ("PBS_NP", "SLURM_CPUS_PER_TASK", "NCPUS"):
        if os.environ.get(key, "").isdigit():
            affinity = min(affinity, int(os.environ[key]))
    if os.environ.get("PBS_NODEFILE"):
        f = Path(os.environ["PBS_NODEFILE"])
        if f.is_file():
            affinity = min(affinity, len(f.read_text().splitlines()))
    requested = os.environ.get("BB_CPUS", cfg["runtime"]["cpus"])
    return max(
        1, min(affinity, affinity if str(requested) == "auto" else int(requested))
    )


def config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    sizes = cfg["train_sizes"]
    screen = cfg["search"]["screen_shots"]
    if (
        not sizes
        or sizes != sorted(set(sizes))
        or sizes[-1] != cfg["shots"]["train"]
        or screen not in sizes
    ):
        raise ValueError(
            "Increasing training sizes must include screening size and end at shots.train"
        )
    if (
        min(cfg["shots"].values()) < 1
        or len(set(cfg["seeds"][s] for s in ("train", "validation", "test"))) != 3
    ):
        raise ValueError("Positive and independently seeded splits are required")
    if (
        min(
            cfg["runtime"][k]
            for k in (
                "batch",
                "sampling_block",
                "sampling_workers",
                "relay_grain",
                "checkpoint_batches",
            )
        )
        < 1
    ):
        raise ValueError("Positive runtime sizes are required")
    if (
        cfg["search"]["subset_orders"] < 1
        or cfg["search"]["finalists"] < 1
        or cfg["search"]["per_family"] < 1
    ):
        raise ValueError("Positive search parameters required")
    if cfg["runtime"].get("relay_workers", 1) < 1:
        raise ValueError("relay_workers must be positive")
    return cfg


def scientific_config(cfg):
    return {
        **{k: v for k, v in cfg.items() if k != "supplement"},
        "runtime": {k: cfg["runtime"][k] for k in ("sampling_block", "relay_grain")},
    }


@contextlib.contextmanager
def locked(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield root


def tasks_bounded(executor, func, items, limit):
    from collections import deque

    it = iter(items)
    pending = deque()
    for item in it:
        pending.append(executor.submit(func, item))
        if len(pending) >= limit:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


@lru_cache(maxsize=3)
def _sampling_circuit(name, p):
    return circuit_for(name, p)


def sample_worker(task):
    name, p, seed, i, start, n = task
    c = _sampling_circuit(name, p)
    rngseed = int(
        np.random.SeedSequence([seed, i]).generate_state(1, dtype=np.uint64)[0]
    )
    x, y = c.compile_detector_sampler(seed=rngseed).sample(
        n, bit_packed=True, separate_observables=True
    )
    return start, np.column_stack((x, y))


def prepare(cfg, root):
    from .bb_graph import ROOT, FIXTURES

    root = Path(root)
    sig = scientific_config(cfg)
    meta = root / "experiment.json"
    if meta.exists() and read(meta) != sig:
        raise ValueError("Different scientific settings: use another run directory")
    dump(meta, sig)
    cir = circuit_for(cfg["circuit"], cfg["p"])
    h, p, a = graph(cir)
    if not (cir.num_observables == 12 and len(a) == len(p)):
        raise ValueError("Expected 12 logical bits on BB72")
    input_id = sha256(ROOT / "fixtures" / FIXTURES[cfg["circuit"]][0])
    path = root / "graph.json"
    graph_info = dict(
        checks=h.shape[0],
        variables=h.shape[1],
        edges=h.nnz,
        observables=12,
        circuit_sha256=hashlib.sha256(str(cir).encode()).hexdigest(),
        template_sha256=input_id,
    )
    if path.exists() and read(path) != graph_info:
        raise ValueError("Circuit identity changed")
    if not path.exists():
        (root / "memory.stim").write_text(str(cir))
        sparse.save_npz(root / "H.npz", h)
        np.savez(root / "faults.npz", p=p, masks=a)
        dump(path, graph_info)
    block = cfg["runtime"]["sampling_block"]
    w = min(cpus(cfg), cfg["runtime"]["sampling_workers"])
    for split, count in cfg["shots"].items():
        dest = root / (split + ".npy")
        meta = root / (split + ".json")
        if meta.exists() and dest.is_file():
            if sha256(dest) != read(meta)["sha256"]:
                raise ValueError(f"Corrupt {split}")
            continue
        tmp = root / (split + ".partial.npy")
        marker = root / (split + ".sampling.json")
        width = (h.shape[0] + 7) // 8 + 2
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            header, dict(descr="|u1", fortran_order=False, shape=(count, width))
        )
        prefix = header.getvalue()
        start = read(marker)["next"] if marker.exists() and tmp.exists() else 0
        if start < 0 or start > count or (start != count and start % block):
            raise ValueError("Invalid sampling checkpoint")
        jobs = (
            (
                cfg["circuit"],
                cfg["p"],
                cfg["seeds"][split],
                s // block,
                s,
                min(block, count - s),
            )
            for s in range(start, count, block)
        )
        with contextlib.ExitStack() as stack:
            stream = stack.enter_context(tmp.open("r+b" if start else "w+b"))
            if start:
                if (
                    stream.read(len(prefix)) != prefix
                    or tmp.stat().st_size < len(prefix) + start * width
                ):
                    raise ValueError("Damaged sampling checkpoint")
                stream.seek(len(prefix) + start * width)
            else:
                stream.write(prefix)
            if w == 1:
                results = map(sample_worker, jobs)
            else:
                pool = stack.enter_context(
                    ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"))
                )
                results = tasks_bounded(pool, sample_worker, jobs, 2 * w)
            next_row = start
            for ix, (s, xy) in enumerate(results, 1):
                if s != next_row or xy.shape[1] != width:
                    raise ArithmeticError("Out-of-order packed block")
                xy.tofile(stream)
                next_row += len(xy)
                if ix % cfg["runtime"]["checkpoint_batches"] == 0:
                    stream.flush()
                    os.fsync(stream.fileno())
                    dump(marker, dict(next=next_row))
            if next_row != count:
                raise ArithmeticError("Incomplete sampling output")
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, dest)
        marker.unlink(missing_ok=True)
        dump(
            meta,
            dict(
                n=count,
                sha256=sha256(dest),
                bitorder="little",
                seed=cfg["seeds"][split],
                block=block,
            ),
        )
        print("sampled", split, count, flush=True)


def batches(root, split, batch, limit=None, start=0):
    root = Path(root)
    m = read(root / "graph.json")["checks"]
    path = root / (split + ".npy")
    layout = np.load(path, mmap_mode="r")
    n, width = layout.shape
    offset = layout.offset
    del layout
    end = n if limit is None else min(n, limit)
    # Sequential reads avoid retaining a growing set of mapped training pages in RSS.
    with path.open("rb") as stream:
        stream.seek(offset + start * width)
        for s in range(start, end, batch):
            size = min(end - s, batch)
            inp = np.fromfile(stream, dtype=np.uint8, count=size * width).reshape(
                size, width
            )
            x = np.ascontiguousarray(
                np.unpackbits(inp[:, :-2], axis=1, bitorder="little")[:, :m]
            )
            y = inp[:, -2].astype(np.uint32) | (inp[:, -1].astype(np.uint32) << 8)
            yield s, x, y


def native(cfg, root):
    from .native import Decoder

    h = sparse.load_npz(root / "H.npz")
    with np.load(root / "faults.npz") as f:
        return Decoder(h, f["p"], f["masks"], {**cfg, "threads": cpus(cfg)})
