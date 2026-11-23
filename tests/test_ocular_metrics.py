"""Checks for the live ocular summary."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "PC"))
from ocular_metrics import summarize, window_summaries, pts_milliseconds


def samples(states, times=None, fractions=None):
    times = times or list(range(0, len(states) * 100, 100))
    return [dict(t_ms=t, left_state=s, right_state=s, left_open_fraction=None if fractions is None else fractions[i],
                 right_open_fraction=None if fractions is None else fractions[i]) for i, (t, s) in enumerate(zip(times, states))]


class OcularTests(unittest.TestCase):
    def test_interblink_interval_does_not_bridge_missing_observations(self):
        rows = samples(["OPEN", "CLOSED", "OPEN", "UNAVAILABLE", "OPEN", "CLOSED", "OPEN"])
        eye = summarize(rows)["eyes"]["left"]
        self.assertEqual(eye["blink_count"], 2)
        self.assertIsNone(eye["mean_interblink_ms"])

    def test_variable_fps_event_and_no_binary_perclos(self):
        rows = samples(["OPEN", "CLOSED", "CLOSED", "OPEN", "OPEN"], [0, 40, 130, 230, 400])
        eye = summarize(rows)["eyes"]["left"]
        self.assertEqual(eye["blink_count"], 1)
        self.assertEqual(eye["median_blink_ms"], 190)
        self.assertAlmostEqual(eye["closed_fraction"], 190 / 400)
        self.assertIsNone(eye["perclos80_fraction"])
        self.assertIsNone(eye["blink_rate_per_min"])

    def test_aperture_needs_provenance(self):
        rows = samples(["OPEN", "CLOSED", "CLOSED", "OPEN"], fractions=[0.9, 0.1, 0.1, 0.9])
        self.assertIsNone(summarize(rows)["eyes"]["left"]["perclos80_fraction"])
        provenance = dict(subject_id="synthetic_fixture", calibration_method="fixture only", source_sha256="a" * 64)
        self.assertAlmostEqual(summarize(rows, aperture_provenance=provenance)["eyes"]["left"]["perclos80_fraction"], 2 / 3)

    def test_unavailable_gap_and_partial_events(self):
        for states, times in ((["OPEN", "CLOSED", "OPEN"], [0, 100, 500]),
                              (["OPEN", "CLOSED", "UNAVAILABLE", "OPEN"], [0, 100, 200, 300]),
                              (["CLOSED", "CLOSED", "OPEN"], [0, 100, 200]),
                              (["OPEN", "CLOSED", "CLOSED"], [0, 100, 200])):
            self.assertEqual(summarize(samples(states, times))["eyes"]["left"]["blink_count"], 0)
        eye = summarize(samples(["UNAVAILABLE"] * 4))["eyes"]["left"]
        self.assertIsNone(eye["closed_fraction"])
        self.assertIsNone(eye["blink_count"])
        self.assertEqual(eye["status"], "UNAVAILABLE")

    def test_false_short_blink_and_long_closure(self):
        eye = summarize(samples(["OPEN", "CLOSED", "OPEN"], [0, 10, 20]))["eyes"]["left"]
        self.assertEqual(eye["blink_count"], 0)
        rows = samples(["OPEN", "CLOSED", "CLOSED", "CLOSED", "OPEN"], [0, 100, 300, 500, 700])
        self.assertEqual(summarize(rows)["eyes"]["left"]["long_closure_count"], 1)

    def test_window_rates_and_reproducibility(self):
        rows = samples(["OPEN"] * 601)
        result = window_summaries(rows)
        self.assertEqual(len(result), 2)
        self.assertFalse(result[0]["partial_window"])
        self.assertEqual(result[0]["eyes"]["left"]["blink_rate_per_min"], 0)
        self.assertEqual(result, window_summaries(rows))
        self.assertTrue(window_summaries(rows[:30])[0]["partial_window"])

    def test_invalid_timestamps_and_fraction(self):
        for times in ([0, 0], [1, 0], [0, float("nan")], [-1, 10]):
            with self.assertRaises(ValueError):
                summarize(samples(["OPEN", "OPEN"], times))
        with self.assertRaises(ValueError):
            summarize(samples(["OPEN", "OPEN"], fractions=[1.1, 1.0]))

    def test_pts_strictness(self):
        for times in ((1, 1.04, 1.11), (1, 1, 1.1), (1, 0.9, 1.1)):
            process = type("Result", (), {"stdout": json.dumps({"frames": [dict(best_effort_timestamp_time=t) for t in times]})})()
            with patch("subprocess.run", return_value=process):
                if times[1] > times[0]:
                    self.assertEqual(pts_milliseconds("fixture"), [0, 40, 110])
                else:
                    with self.assertRaises(ValueError):
                        pts_milliseconds("fixture")
