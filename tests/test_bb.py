"""Regression checks for 12-bit decisions, DEM columns, and the packed loss."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from membp.bb_graph import circuit_for, graph, logical_masks, observable_matrix
from membp.bb_analysis import readout
from membp.bb_predict import pack, unpack
from membp.bb_io import config as load_config, prepare, read, dump
from membp.native import Decoder, Policy
from membp.scalar import decode_one


class TestBB(unittest.TestCase):
    def test_high_bits_and_oracle(self):
        h = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.uint8)
        masks = np.array([1, 2048, 257], dtype=np.uint32)
        syndromes = np.array([[1, 1, 0], [0, 1, 1], [1, 1, 1]], dtype=np.uint8)
        prior = [0.2, 0.13, 0.08]
        cfg = dict(threads=2, max_iter=4, llr_clip=128, gamma_bounds=[-0.95, 0.95])
        policy = Policy("tiny", "smooth4", 0.1, 0.0, 0.25, (0.02, 0, 0.1, -0.2))
        result = Decoder(sparse.csr_matrix(h), prior, masks, cfg).run(syndromes, policy)
        np.testing.assert_array_equal(result[:, 1], [2049, 2305, 2304])
        for i, syndrome in enumerate(syndromes):
            oracle = decode_one(h, prior, masks, syndrome, policy, cfg)[0]
            np.testing.assert_array_equal(oracle, result[i])
        np.testing.assert_array_equal(np.stack(unpack(pack(result)), axis=1), result)

    @unittest.skipUnless(
        importlib.util.find_spec("tempo_bp"), "optional author integration"
    )
    def test_upstream_graph(self):
        from tempo_bp.dem import dem_to_matrices

        for family, shape in [
            ("z_basis", (252, 2232)),
            ("tempo_x", (252, 2232)),
            ("z_joint", (432, 16164)),
        ]:
            circuit = circuit_for(family, 0.003)
            h, p, a = graph(circuit)
            ref = dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
            self.assertEqual(h.shape, shape)
            self.assertEqual((h != ref.check_matrix).nnz, 0)
            self.assertEqual((observable_matrix(a) != ref.observables_matrix).nnz, 0)
            np.testing.assert_array_equal(p, ref.priors)
            self.assertEqual(circuit.num_observables, 12)

    def test_resume_partial_sample(self):
        cfg = load_config(
            Path(__file__).resolve().parents[1] / "configs/bb72_smoke.yaml"
        )
        cfg["shots"] = {"train": 37}
        cfg["runtime"].update(
            sampling_workers=1, sampling_block=8, checkpoint_batches=2
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            prepare(cfg, root)
            correct = read(root / "train.json")["sha256"]
            arr = np.load(root / "train.npy", mmap_mode="r")
            first = arr.offset + 16 * arr.shape[1]
            del arr
            path = root / "train.npy"
            partial = root / "train.partial.npy"
            path.rename(partial)
            with partial.open("r+b") as f:
                f.truncate(first + 1)
            (root / "train.json").unlink()
            dump(root / "train.sampling.json", dict(next=16))
            prepare(cfg, root)
            self.assertEqual(read(root / "train.json")["sha256"], correct)

    def test_joint_failure_definition_and_pairing(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            np.save(
                root / "test.npy", np.array([[0, 0, 8], [0, 1, 0], [0, 0, 0]], np.uint8)
            )
            codes = pack(np.array([[1, 0, 2], [1, 1, 1], [0, 0, 10]]))
            reference = pack(np.array([[1, 2048, 2], [1, 1, 1], [1, 0, 1]]))
            met, delta = readout(
                root,
                "test",
                {"model": codes, "alias": codes, "ref": reference},
                "model",
                batch=1,
            )
            row = met.iloc[0]
            self.assertEqual((row.failed, row.invalid, row.wrong_valid), (2, 1, 1))
            self.assertEqual(delta.set_index("other").at["alias", "hi95_pp"], 0.0)
            self.assertEqual(delta.set_index("other").at["ref", "primary_only"], 2)
            np.testing.assert_array_equal(
                logical_masks(np.eye(12, dtype=np.uint8)), 1 << np.arange(12)
            )
