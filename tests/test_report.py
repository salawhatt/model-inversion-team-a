"""Проверка чисел из доклада без сети, моделей и исходных изображений."""

import csv
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_table(name):
    with (ROOT / 'results' / name).open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


class ReportTests(unittest.TestCase):
    def test_loss_trace_and_minimum(self):
        trace = read_table('red_loss.csv')
        self.assertEqual(len(trace), 8001)
        for i, row in enumerate(trace):
            self.assertEqual(int(row['step']), i)
            self.assertEqual(int(row['seed']), 44)
            expected = float(row['CE']) + 100 * float(row['BN']) + 0.01 * float(row['TV'])
            self.assertAlmostEqual(float(row['loss']), expected, delta=4e-7 * max(expected, 1))
        best = min(trace, key=lambda row: float(row['loss']))
        self.assertEqual([x for x in trace if int(x['best_step'])], [best])
        self.assertEqual(int(best['step']), 7882)
        runs = read_table('red_restarts.csv')
        self.assertEqual([int(row['seed']) for row in runs], [42, 43, 44])
        winner = min(runs, key=lambda row: float(row['objective']))
        self.assertEqual(int(winner['restart']), 3)
        self.assertAlmostEqual(float(winner['objective']), float(best['loss']))

    def test_replay_is_separate(self):
        frames = read_table('red_shape_steps.csv')
        trace = read_table('red_loss.csv')
        self.assertEqual([int(row['step']) for row in frames], [0, 25, 50, 250, 1600])
        for row in frames:
            self.assertEqual(row['source'], 'replay')
            self.assertEqual(row['class'], '2')
            self.assertTrue((ROOT / 'figures' / 'red' / row['filename']).is_file())
            total = sum(float(row[k]) for k in ('p_circle', 'p_rectangle', 'p_triangle'))
            self.assertAlmostEqual(total, 1, places=6)
            self.assertAlmostEqual(float(row['recorded_loss']), float(trace[int(row['step'])]['loss']))


if __name__ == '__main__':
    unittest.main()
