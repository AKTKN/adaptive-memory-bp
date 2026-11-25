"""Upstream Relay-BP driver. Also runs in a separate CPython with the binary wheel."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import numpy as np
from scipy import sparse
from .bb_memory import discard_pages

_state = {}


def init(root, split, recipe, settings):
    from relay_bp.bp import RelayDecoderF64
    import importlib.metadata

    if importlib.metadata.version("relay-bp") != "0.2.2":
        raise ValueError("Use relay-bp==0.2.2")
    root = Path(root)
    h = sparse.load_npz(root / "H.npz")
    with np.load(root / "faults.npz") as g:
        p, masks = g["p"], g["masks"]
    layout = np.load(root / (split + ".npy"), mmap_mode="r")
    _state.update(
        cls=RelayDecoderF64,
        h=h,
        p=p,
        masks=masks,
        stream=(root / (split + ".npy")).open("rb"),
        width=layout.shape[1],
        offset=layout.offset,
        recipe=recipe,
        settings=settings,
    )


def task(bounds):
    start, end = bounds
    s = _state
    pre, legs, steps, wanted = s["recipe"]
    h = s["h"]
    cfg = s["settings"]
    decoder = s["cls"](
        check_matrix=h,
        error_priors=s["p"],
        gamma0=cfg["gamma0"],
        gamma_dist_interval=tuple(cfg["interval"]),
        alpha=cfg["alpha"],
        max_data_value=cfg["cap"],
        pre_iter=pre,
        num_sets=legs,
        set_max_iter=steps,
        stop_nconv=wanted,
        seed=cfg["seed"] + start,
    )
    stream = s["stream"]
    stream.seek(s["offset"] + start * s["width"])
    inp = np.fromfile(stream, dtype=np.uint8, count=(end - start) * s["width"]).reshape(
        end - start, s["width"]
    )[:, :-2]
    x = np.unpackbits(inp, axis=1, bitorder="little")[:, : h.shape[0]]
    out = np.empty(len(x), dtype=np.uint32)
    for i, row in enumerate(x):
        r = decoder.decode_detailed(np.ascontiguousarray(row))
        corr = r.decoding
        if (
            np.array_equal((h @ corr) & 1, row) != bool(r.success)
            or not 0 < r.iterations <= pre + legs * steps
        ):
            raise ArithmeticError("Returned correction failed parity or budget check")
        mask = int(
            np.bitwise_xor.reduce(
                s["masks"], where=corr.astype(bool), initial=np.uint32(0)
            )
        )
        out[i] = (int(r.iterations) << 13) | (int(r.success) << 12) | mask
    return start, out


def run(root, split, destination, n, grain, workers, recipe, settings):
    dest = Path(destination)
    if dest.exists():
        return
    temp = dest.with_suffix(".partial.npy")
    progress = dest.with_suffix(".progress")
    start = int(progress.read_text()) if temp.exists() and progress.exists() else 0
    arr = np.lib.format.open_memmap(
        temp, mode="r+" if start else "w+", dtype=np.uint32, shape=(n,)
    )
    jobs = ((s, min(s + grain, n)) for s in range(start, n, grain))

    def blocking(pool):
        queue = deque()
        for item in jobs:
            queue.append(pool.submit(task, item))
            if len(queue) >= 2 * workers:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()

    ctx = ProcessPoolExecutor(
        min(workers, max(1, (n - start + grain - 1) // grain)),
        mp_context=mp.get_context("spawn"),
        initializer=init,
        initargs=(root, split, recipe, settings),
    )
    with ctx:
        for j, (i, o) in enumerate(blocking(ctx)):
            arr[i : i + len(o)] = o
            if (j + 1) % 64 == 0:
                discard_pages(arr, flush=True)
                marker = progress.with_suffix(".progress.tmp")
                marker.write_text(str(i + len(o)))
                os.replace(marker, progress)
    discard_pages(arr, flush=True)
    del arr
    os.replace(temp, dest)
    progress.unlink(missing_ok=True)


if __name__ == "__main__":
    import sys

    run(**json.loads(sys.stdin.read()))
