"""Circuit-level BB72 inputs. Fault columns carry a mask of all 12 observables."""

from pathlib import Path
import hashlib
import numpy as np
from scipy import sparse
import stim

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = {
    "z_basis": ("bb72_z6_basis_p0003.stim", 0.003),
    "z_joint": ("bb72_z6_p0003.stim", 0.003),
    "tempo_x": ("bb72_x6_tempo_p0004.stim", 0.004),
}
NOISE = {"X_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "Y_ERROR"}


def circuit_for(name, p):
    fname, nominal = FIXTURES[name]
    if not 0 < p < 0.5:
        raise ValueError("Expected 0 < circuit noise probability < 0.5")
    path = ROOT / "fixtures" / fname
    template = stim.Circuit.from_file(path)
    if p == nominal:
        return template

    # Templates contain a single uniform gate-level rate, including measurement/reset flips.
    def rescale(circuit):
        new = stim.Circuit()
        for op in circuit:
            if isinstance(op, stim.CircuitRepeatBlock):
                new.append(
                    stim.CircuitRepeatBlock(op.repeat_count, rescale(op.body_copy()))
                )
            elif op.name in NOISE:
                if not np.allclose(op.gate_args_copy(), [nominal], rtol=0, atol=1e-13):
                    raise ValueError("Unrecognized gate noise in BB template")
                new.append(op.name, op.targets_copy(), [p])
            else:
                new.append(op)
        return new

    return rescale(template)


def graph(circuit):
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    signatures = {}
    for op in dem:
        if op.type != "error":
            continue
        checks = set()
        mask = 0
        for t in op.targets_copy():
            if t.is_relative_detector_id():
                checks.symmetric_difference_update((t.val,))
            elif t.is_logical_observable_id():
                mask ^= 1 << t.val
            elif t.is_separator():
                raise ValueError("Expected undecomposed DEM")
        if not checks and not mask:
            continue
        key = (tuple(sorted(checks)), mask)
        prev = signatures.get(key, 0.0)
        prob = op.args_copy()[0]
        signatures[key] = prev * (1 - prob) + prob * (1 - prev)
    rows = []
    cols = []
    masks = []
    priors = []
    # First-seen order is also the order in the TEMPO reference toolchain.
    for (checks, mask), prob in signatures.items():
        i = len(priors)
        rows.extend(checks)
        cols.extend([i] * len(checks))
        masks.append(mask)
        priors.append(prob)
    h = sparse.csr_matrix(
        (np.ones(len(rows), np.uint8), (rows, cols)),
        shape=(circuit.num_detectors, len(priors)),
    )
    return h, np.array(priors), np.array(masks, dtype=np.uint32)


def observable_matrix(masks, k=12):
    return sparse.csr_matrix(
        ((masks[:, None] >> np.arange(k, dtype=np.uint32)) & 1).T.astype(np.uint8)
    )


def logical_masks(bits):
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    return bits.astype(np.uint32) @ (
        np.uint32(1) << np.arange(bits.shape[1], dtype=np.uint32)
    )


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
