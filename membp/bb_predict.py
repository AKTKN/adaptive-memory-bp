"""Bounded decoding and record layout. One file per arm for randomized references."""

import os
import fcntl
import json
import subprocess
import sys
import numpy as np
from scipy import sparse
from .bb_io import batches, cpus, dump, read
from .bb_memory import discard_pages
from .bb_graph import logical_masks, observable_matrix, ROOT


def pack(a):
    if (
        not np.all((a[:, 0] == 0) | (a[:, 0] == 1))
        or np.any(a[:, 1] < 0)
        or np.any(a[:, 2] <= 0)
        or np.any(a[:, 2] >= 2**19)
        or np.any(a[:, 1] >= 4096)
    ):
        raise ValueError("Decision outside the packed BB72 representation")
    a = a.astype(np.uint32)
    return (a[:, 2] << 13) | (a[:, 0] << 12) | a[:, 1]


def unpack(packed):
    a = np.asarray(packed, np.uint32)
    return (a >> 12) & 1, a & 4095, a >> 13


def relay(cfg, root, split, name, recipe, n=None, original=False):
    ref = os.environ.get("RELAY_PYTHON", sys.executable)
    settings = cfg["comparison"]
    dest = root / f"{name}.{split}.npy"
    payload = dict(
        root=str(root.resolve()),
        split=split,
        destination=str(dest.resolve()),
        n=n or cfg["shots"][split],
        grain=cfg["runtime"]["relay_grain"],
        workers=min(cpus(cfg), int(cfg["runtime"].get("relay_workers", cpus(cfg)))),
        recipe=recipe,
        settings=dict(
            gamma0=settings["relay_gamma0"],
            interval=settings["relay_interval"],
            seed=cfg["seeds"]["relay"],
            alpha=None if original else 1.0,
            cap=None if original else cfg["llr_clip"],
        ),
    )
    # The same fixed reference may be requested by two analysis stages.
    with dest.with_suffix(".lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if dest.exists() and np.load(dest, mmap_mode="r").shape != (payload["n"],):
            raise ValueError("Relay result size changed. Use a fresh run directory.")
        if not dest.exists():
            subprocess.run(
                [ref, "-m", "membp.bb_relay_worker"],
                cwd=ROOT,
                input=json.dumps(payload),
                text=True,
                check=True,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
    return dest


def tempo(cfg, root, split, name, cap, n=None):
    from tempo_bp import TempoBP, load_profile

    dest = root / f"{name}.{split}.npy"
    n = n or cfg["shots"][split]
    profile = load_profile("bb72").replace(total_iter=cap, seed=cfg["seeds"]["tempo"])
    profile_path = root / (name + "_profile.json")
    if dest.exists():
        if np.load(dest, mmap_mode="r").shape != (n,):
            raise ValueError("TEMPO result size changed")
        if profile_path.exists() and read(profile_path) != profile.as_dict():
            raise ValueError("TEMPO profile changed; choose a different run directory")
        if not profile_path.exists():
            dump(profile_path, profile.as_dict())
        return dest
    h = sparse.load_npz(root / "H.npz")
    with np.load(root / "faults.npz") as f:
        prior, masks = f["p"], f["masks"]
    A = observable_matrix(masks)
    d = TempoBP(h, prior, profile)
    partial = dest.with_suffix(".partial.npy")
    check = dest.with_suffix(".progress.json")
    start = read(check)["next"] if partial.exists() and check.exists() else 0
    arr = np.lib.format.open_memmap(
        partial, mode="r+" if start else "w+", dtype=np.uint32, shape=(n,)
    )
    # Bound intermediate bit matrices returned by the author's Rust extension.
    batch = min(cfg["runtime"]["batch"], max(1, 8388608 // h.shape[1]))
    for j, (s, x, _) in enumerate(batches(root, split, batch, n, start)):
        v = d.decode_batch(x, shot_offset=s)
        dec = v["decoding"]
        obs = logical_masks(((A @ dec.T) & 1).T)
        valid = np.all(((h @ dec.T) & 1).T == x, axis=1)
        if not np.array_equal(valid, v["valid"]) or np.any(v["iterations"] > cap):
            raise ArithmeticError("TEMPO-BP parity/cap discrepancy")
        arr[s : s + len(x)] = pack(np.column_stack((valid, obs, v["iterations"])))
        if (j + 1) % cfg["runtime"]["checkpoint_batches"] == 0:
            discard_pages(arr, flush=True)
            dump(check, dict(next=s + len(x)))
    discard_pages(arr, flush=True)
    del arr
    os.replace(partial, dest)
    check.unlink(missing_ok=True)
    dump(profile_path, profile.as_dict())
    return dest


def native_family(cfg, root, split, ids, filename, models):
    from .bb_io import native

    dest = root / (filename + ".npy")
    index = root / (filename + ".json")
    n = cfg["shots"][split]
    ids = list(map(int, ids))
    if dest.exists() and index.exists():
        if read(index) != ids or np.load(dest, mmap_mode="r").shape != (len(ids), n):
            raise ValueError("Frozen predictions changed shape or policy list")
        return dest
    partial = root / (filename + ".partial.npy")
    check = root / (filename + ".progress.json")
    completed = (
        read(check)
        if check.exists() and partial.exists()
        else {"ids": ids, "row": 0, "next": 0}
    )
    if completed["ids"] != ids:
        raise ValueError("Candidate list changed")
    arr = np.lib.format.open_memmap(
        partial,
        mode="r+" if check.exists() and partial.exists() else "w+",
        dtype=np.uint32,
        shape=(len(ids), n),
    )
    d = native(cfg, root)
    for i in range(completed["row"], len(ids)):
        start = completed["next"] if i == completed["row"] else 0
        for j, (s, x, _) in enumerate(
            batches(root, split, cfg["runtime"]["batch"], n, start)
        ):
            arr[i, s : s + len(x)] = pack(d.run(x, models[ids[i]]))
            if (j + 1) % cfg["runtime"]["checkpoint_batches"] == 0:
                discard_pages(arr, flush=True)
                dump(check, dict(ids=ids, row=i, next=s + len(x)))
        discard_pages(arr, flush=True)
        dump(check, dict(ids=ids, row=i + 1, next=0))
    del arr
    os.replace(partial, dest)
    dump(index, ids)
    check.unlink(missing_ok=True)
    return dest
