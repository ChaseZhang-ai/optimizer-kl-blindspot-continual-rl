"""Small regression and negative tests. None loads model weights or benchmarks."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("analysis", "experiments")]
import mbpp_runner
from common import integrity, read
from run import catalogue, command


class ArtifactTests(unittest.TestCase):
    def test_kernel_checks_every_cpu(self):
        from reproduce import supports_replay_kernel

        cpu = "flags\t: avx avx2 fma\n"
        self.assertTrue(supports_replay_kernel(cpu + cpu))
        self.assertFalse(supports_replay_kernel(""))
        self.assertFalse(supports_replay_kernel(cpu + "flags: avx fma\n"))
        self.assertFalse(supports_replay_kernel("flags: avx avx2\n"))

    def test_input_manifest(self):
        integrity()

    def test_configurations(self):
        configs = catalogue()
        self.assertEqual(len(configs), 40)
        self.assertEqual(len({d["output"] for d in configs.values()}), 40)
        for d in configs.values():
            self.assertIn(d["script"], command(d)[2])
            self.assertTrue(d["output"].startswith("build/fresh/"))

    def test_mbpp_requires_isolation(self):
        with patch("mbpp_runner.shutil.which", return_value=None), self.assertRaises(RuntimeError):
            mbpp_runner.preflight()
        with patch("mbpp_runner._worker", return_value=True), self.assertRaises(RuntimeError):
            mbpp_runner.preflight()

    def test_accuracy_and_bwt(self):
        from four_task import metrics

        d = read(ROOT / "data/exp2_4task/q25_3b_jmadam_s101.json")
        self.assertAlmostEqual(metrics(d)["avg_acc"], 0.73125)
        d["matrix"]["after_mbpp"]["mbpp"] = 0.0
        with self.assertRaises(ValueError):
            metrics(d)

    def test_two_seed_result_is_independent(self):
        from four_task import build_four

        (ROOT / "build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
            result = build_four(ROOT / "data", Path(tmp), archive=True)
            self.assertEqual(result["n_item_files"], 15)
            paired = result["seeds_101_202"]
            self.assertAlmostEqual(paired["adamw"]["avg_acc"]["mean"], 0.3625)
            self.assertAlmostEqual(paired["jmadam"]["avg_acc"]["mean"], 0.646875)
            self.assertEqual(result["runs"]["q25_3b_jmadam_s42"]["source"], "paper only (rounded)")
            with self.assertRaises(ValueError):
                build_four(ROOT / "data", Path(tmp), archive=False)

    def test_missing_configuration_is_runnable(self):
        row = catalogue()["q25_3b_jmadam_s42"]
        self.assertFalse((ROOT / "data/exp2_4task/q25_3b_jmadam_s42.json").exists())
        self.assertEqual(
            [row["args"][k] for k in ("opt", "agg", "alpha", "seed")], ["jm_adam", "max", 1, 42]
        )


if __name__ == "__main__":
    unittest.main()
