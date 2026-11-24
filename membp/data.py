"""Stim circuit sampling and construction of the exact projected DEM signatures."""
import hashlib
import json
from pathlib import Path

import numpy as np
import stim
from scipy import sparse


def circuit_for(config):
    p = config["p"]
    return stim.Circuit.generated(
        "surface_code:rotated_memory_" + config["basis"], distance=config["distance"],
        rounds=config["rounds"], after_clifford_depolarization=p,
        before_round_data_depolarization=p, after_reset_flip_probability=p,
        before_measure_flip_probability=p)


def make_graph(circuit, sector):
    if circuit.num_observables != 1:
        raise ValueError("This memory benchmark requires one observable.")
    coords = circuit.get_detector_coordinates()
    if sector == "joint":
        selected = list(range(circuit.num_detectors))
    elif sector == "basis":
        initial = {tuple(v[:2]) for v in coords.values() if v[2] == 0}
        selected = [i for i in range(circuit.num_detectors) if tuple(coords[i][:2]) in initial]
    else:
        raise ValueError("sector must be basis or joint")
    lookup = {det: i for i, det in enumerate(selected)}
    signatures = {}
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    for op in dem:
        if op.type != "error":
            continue
        dets = set()
        logical = 0
        for target in op.targets_copy():
            if target.is_relative_detector_id() and target.val in lookup:
                dets.symmetric_difference_update([lookup[target.val]])
            elif target.is_logical_observable_id():
                logical ^= 1
            elif target.is_separator():
                raise ValueError("Use an undecomposed detector error model")
        if dets or logical:
            key = (tuple(sorted(dets)), logical)
            old = signatures.get(key, 0.0)
            prob = op.args_copy()[0]
            signatures[key] = old + prob - 2 * old * prob
    rows, cols, actions, priors = [], [], [], []
    for j, ((checks, logical), prob) in enumerate(sorted(signatures.items())):
        rows.extend(checks)
        cols.extend([j] * len(checks))
        actions.append(logical)
        priors.append(prob)
    H = sparse.csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                          shape=(len(selected), len(priors)))
    return H, np.array(actions, np.uint8), np.array(priors, np.float64), np.array(selected, np.int32)


def prepare(config, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    circuit = circuit_for(config)
    H, actions, priors, selected = make_graph(circuit, config["sector"])
    if len(set(config["seeds"][s] for s in ("train","validation","test"))) != 3:
        raise ValueError("Each split requires an independent seed")
    (directory / "memory.stim").write_text(str(circuit))
    (directory / "memory.dem").write_text(str(circuit.detector_error_model(decompose_errors=False)))
    sparse.save_npz(directory / "checks.npz", H)
    np.savez(directory / "graph.npz", action=actions, prior=priors, selected=selected)
    metadata = {"stim": stim.__version__, "detectors": circuit.num_detectors, "used_checks": H.shape[0],
                "variables": H.shape[1], "edges": H.nnz, "splits": {}}
    for name in ("train", "validation", "test"):
        seed = config["seeds"][name]
        count = int(config["shots"][name])
        det, obs = circuit.compile_detector_sampler(seed=seed).sample(count, separate_observables=True)
        # Save full detector records so the same shots can also be used for joint decoding.
        packed = np.packbits(det, axis=1, bitorder="little")
        labels = obs[:,0].astype(np.uint8)
        np.savez_compressed(directory / (name + ".npz"), packed=packed, y=labels)
        metadata["splits"][name] = {"seed": seed, "shots": count, "sha256_unpacked_bytes":
            hashlib.sha256(det.tobytes()+labels.tobytes()).hexdigest()}
    (directory / "data.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def split_data(directory, name):
    directory = Path(directory)
    with np.load(directory / (name + ".npz")) as a, np.load(directory / "graph.npz") as g:
        det = np.unpackbits(a["packed"], axis=1, bitorder="little")
        return np.ascontiguousarray(det[:,g["selected"]]), a["y"].copy()
