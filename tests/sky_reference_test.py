"""No model or accelerator required. Exercise complete THWC comparison and integrity checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import compare_sky_replays as native

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reference_video as rv


class ReplayComparison(unittest.TestCase):
    def test_native_measurement(self):
        def measured(scale):
            report = {"warmup": 2, "repeats": 5, "runs": []}
            for i, stage in enumerate(["first"] + ["warmup"] * 2 + ["repeat"] * 5):
                report["runs"].append(dict(stage=stage, ms=(100+i)*scale,
                                           h2d_bytes=300*scale, d2h_bytes=300*scale,
                                           activation_bytes=500*scale, weight_bytes=100*scale))
            return dict(label="fixture", mode="block", ffn_bits=32, timings=native.summarize(report),
                        effective_path="legacy")
        identity = dict(seed=42, config_sha256="fixed")
        a = np.zeros((4, 3), dtype=np.float32)
        b = a.copy()
        b[3, 2] = 1
        baseline = (identity, {"initial": a, "block": a}, measured(1))
        candidate = (identity, {"initial": a, "block": b}, measured(.4))
        result = native.compare(baseline, candidate)
        self.assertTrue(result["block_performance_target"])
        self.assertFalse(result["within_unit_tolerance"])
        self.assertAlmostEqual(result["repeat_speedup"], 2.5)
        self.assertIn("105.00", native.table([baseline[2], result]))
        with self.assertRaises(ValueError):
            native.compare(baseline, (dict(identity, seed=43), *candidate[1:]))
        with self.assertRaises(ValueError):
            native.compare(baseline, (identity, {"initial": b, "block": a}, measured(1)))
        frames = np.zeros((3, 4, 4, 3), dtype=np.uint8)
        frames[2] += 2
        self.assertEqual(native.rgb_diagnostics(frames, None)["adjacent_mean_abs"], [0., 2.])

    def test_full_tensor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shape = [3, 2, 2, 16]
            common = dict(revision="test", seed=42, fps=24, duration_ms=250, inference_frames=9,
                          input_sha256="source", prompt_sha256="motion", padded_sha256="padded")
            reference = dict(common, size=[4, 4], output_frames=6, profile="fp32")
            replay = dict(common, width=4, height=4, frames=6, mode="full", status="complete", kind="video",
                          manifest_sha256=rv.digest(rv.MANIFEST), conditioning="image", precision="fp32",
                          latent_shape_thwc=shape, steps=30, scheduler="UniPC-bh2", flow_shift=5,
                          guidance=5, ffn_bits=32, all_steps=True, tensors={}, latent_samples={})
            for i in range(31):
                name = str(i) if i else "initial"
                array = rv.initial(i, shape)
                np.save(root / (f"latent-{i}.npy" if i else "initial.npy"), array)
                reference[name] = rv.sample(array)
                if i == 15:
                    array[2, 1, 1, 15] += 1
                array.tofile(root / f"{name}.f32")
                replay["tensors"][name] = dict(elements=array.size, sha256=rv.sample(array)["sha256"])
                replay["latent_samples"][name] = rv.sample(array)["values"]
            video = bytes(4*4*6*3)
            (root / "video.rgb").write_bytes(video)
            (root / "reference.rgb").write_bytes(video)
            reference["output_sha256"] = rv.digest(root / "reference.rgb")
            replay["rgb"] = dict(bytes=len(video), sha256=reference["output_sha256"])
            (root / "report.json").write_text(json.dumps(replay), encoding="utf-8")
            result = rv.compare_replay(root, root, reference, True)
            self.assertFalse(result["within_relative_l2"])
            self.assertEqual(result["rgb_errors"]["max_abs"], 0)
            self.assertEqual(len(result["latent_errors"]), 31)
            self.assertEqual(result["latent_errors"]["15"]["first_excess_index"], [2, 1, 1, 15])
            self.assertIsNone(result["latent_errors"]["30"]["first_excess"])
            with self.assertRaises(ValueError):
                rv.compare_replay(root, root, dict(reference, prompt_sha256="changed"), False)
            (root / "30.f32").write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                rv.compare_replay(root, root, reference, False)


if __name__ == "__main__":
    unittest.main()
