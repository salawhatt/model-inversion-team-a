"""Проверки Red на CPU без исходных изображений, загрузок и обученных весов."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from lab.attacks import invert_with_restarts
from lab.models import SmallCNN
from lab.red import attack_options
from replay import save_stages


class RedTests(unittest.TestCase):
    def test_published_settings(self):
        table = Path(__file__).resolve().parents[1] / "results" / "red_settings.csv"
        with table.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 7)
        for r in rows:
            with self.subTest(dataset=r["dataset_kind"], model=r["model"], method=r["method"]):
                meta = dict(team="B", model_name=r["model"], dataset_kind=r["dataset_kind"])
                options = attack_options(meta, r["method"])
                for key in ("steps", "n_restarts", "lr", "lambda_bn", "lambda_tv",
                            "lambda_l2", "first_bn_multiplier", "jitter"):
                    self.assertEqual(options[key], float(r[key]))
                self.assertEqual(options.get("geometry_preset"), r["geometry_preset"] or None)
                self.assertEqual(options["pyramid"], [16, 32, 64] if r["pyramid"] else None)
                self.assertEqual(options.get("optimize_assignment", False),
                                 r["dataset_kind"] == "geometry_control")

    def test_incompatible_handoff(self):
        with self.assertRaises(ValueError):
            attack_options(dict(team="A", model_name="smallcnn"), "bn_shape_r3")
        with self.assertRaises(ValueError):
            attack_options(dict(team="B", model_name="smallcnn", dataset_kind="geometry_control"),
                           "bn_batch")

    def test_replay_stops_after_two_steps(self):
        model = SmallCNN().eval()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "frames"
            save_stages(model, dict(team="B", model_name="smallcnn"), out, checkpoints=(0, 2))
            with (out / "stages.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["step"]) for r in rows], [0] * 5 + [2] * 5)
            for row in rows:
                self.assertTrue((out / row["filename"]).is_file())
                self.assertAlmostEqual(sum(float(row[k]) for k in
                                           ("p_circle", "p_rectangle", "p_triangle")), 1, places=6)
            self.assertFalse(any(layer._forward_hooks for layer in model.modules()))

    def test_shape_optimizes_inputs_only(self):
        # Короткая проверка алгоритма на случайных весах. Никаких файлов с данными.
        torch.manual_seed(42)
        model = SmallCNN().eval()
        original_state = {k: v.clone() for k, v in model.state_dict().items()}
        options = attack_options(dict(team="B", model_name="smallcnn"), "bn_shape_r3")
        options.update(steps=2, n_restarts=2)
        images, info = invert_with_restarts(model, return_info=True, **options)
        self.assertEqual(tuple(images.shape), (5, 3, 64, 64))
        self.assertTrue(((images >= 0) & (images <= 1)).all())
        self.assertEqual(len(info["trace"]), 3)
        self.assertEqual(len(info["restarts"]), 2)
        self.assertEqual(info["objective"], min(r["objective"] for r in info["restarts"]))
        self.assertEqual(info["best_step"], min(info["trace"], key=lambda r: r["objective"])["step"])
        for r in info["trace"]:
            expected = r["ce"] + 100 * r["bn"] + 0.01 * r["tv"]
            self.assertAlmostEqual(r["objective"], expected, delta=1e-6 * max(1, expected))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(original_state[key], value), key)


if __name__ == "__main__":
    unittest.main()
