import unittest

import numpy as np

from algorithms.base import ContinuousPitchAlgorithm
from long_audio import excerpt, measure


class Clips:
    sample_rate, hop_size = 16000, 256
    fmin, fmax = 65, 1200

    def __len__(self):
        return 2

    def role(self, index):
        return ("valid", "test")[index]

    def key(self, index):
        return str(index)

    def __getitem__(self, index):
        if self.role(index) != "test":
            raise AssertionError("Validation clip used")
        return {"audio": np.ones(64000 + 30, np.float32), "pitch": np.full(250, 220.),
                "trusted": np.ones(250, bool)}


class DropsLastSection(ContinuousPitchAlgorithm):
    def _extract_raw_pitch_and_periodicity(self, audio):
        if len(audio) != 60 * self.sample_rate:
            raise AssertionError("Probe split into short inputs")
        times = self._compute_target_times(len(audio))
        return times, np.full(len(times), 220.), (times < 40).astype(float)


class LongInputTests(unittest.TestCase):
    def test_alignment_and_levels(self):
        audio, pitch, _, keep, sources = excerpt(Clips())
        self.assertEqual(len(audio), 320000)
        self.assertEqual(len(pitch), 1250)
        self.assertEqual(sources, [("1", 250)] * 5)
        self.assertEqual(keep.sum(), 5 * (250 - 14))
        self.assertAlmostEqual(float(np.max(audio)), .9)

    def test_drop_visible_in_one_call(self):
        result = measure(Clips(), DropsLastSection)
        self.assertEqual(result["sections"]["before"]["pitch_f1"], 1.)
        self.assertEqual(result["sections"]["after"]["pitch_f1"], 0.)
        self.assertEqual(result["delta"], -1.)


if __name__ == "__main__":
    unittest.main()
