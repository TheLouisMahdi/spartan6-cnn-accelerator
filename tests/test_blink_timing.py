"""Blink timing for the CPU that joins left and right eye results."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"PC"))
from blink_timing import BinocularTimer, quantize_score


def traces():
    """Named (expected totals, expected long totals, capture-ms/score pairs), no human data."""
    return {
        "fast_one_closed_sample": (1, 0, [(0,0,0),(33,1,1),(66,0,0)]),
        "below_30ms": (0, 0, [(0,0,0),(33,1,1),(53,0,0)]),
        "slow_2_seconds": (1, 1, [(0,0,0)] + [(t,1,1) for t in range(33,2034,100)] + [(2066,0,0)]),
        "asymmetric_overlap": (1, 0, [(0,0,0),(33,1,0),(66,1,1),(99,0,1),(132,0,0)]),
        "late_second_eye": (0, 0, [(0,0,0),(33,1,0),(133,1,0),(199,1,1),(232,0,1),(265,0,0)]),
        "wink": (0, 0, [(0,0,0),(33,1,0),(66,1,0),(99,0,0)]),
        "crossed_winks": (0, 0, [(0,0,0),(33,1,0),(66,0,1),(99,0,0)]),
        "missing_eye": (0, 0, [(0,0,0),(33,1,1),(50,None,1),(66,0,0)]),
        "capture_gap": (0, 0, [(0,0,0),(33,1,1),(500,0,0)]),
        "start_closed": (0, 0, [(0,1,1),(33,1,1),(66,0,0)]),
        "gap_250_boundary": (1, 0, [(0,0,0),(33,1,1),(283,0,0)]),
        "gap_251_rejected": (0, 0, [(0,0,0),(33,1,1),(284,0,0)]),
        "unknown_deadband": (0, 0, [(0,.5,.5),(33,1,1),(66,0,0)]),
        "hysteresis": (1, 0, [(0,0,0),(33,.55,.55),(66,1,1),(99,.45,.45),(132,0,0)]),
        "uint32_wrap": (1, 0, [(0xffffffe0,0,0),(0xfffffffe,1,1),(32,0,0)]),
        "sync_150_boundary": (1, 0, [(0,0,0),(30,1,0),(180,1,1),(210,0,1),(240,0,0)]),
        "reclosing_in_partial_cycle": (0, 0, [(0,0,0),(30,1,0),(60,1,1),(90,0,1),(120,1,1),(150,0,0)]),
        "two_cycles": (2, 0, [(0,0,0),(33,1,1),(66,0,0),(99,1,1),(132,0,0)]),
    }


class TimingTests(unittest.TestCase):
    def test_fast_one_closed_sample_has_33ms_duration(self):
        timer=BinocularTimer()
        timer.update(0,0,0);timer.update(1,1,33)
        result=timer.update(0,0,66)
        self.assertTrue(result.event)
        self.assertEqual((result.count,result.last_left_ms,result.last_right_ms,result.last_overlap_ms),(1,33,33,33))

    def test_current_elapsed_and_slow_duration_are_retained(self):
        timer=BinocularTimer();timer.update(0,0,0);timer.update(1,1,33)
        for t in range(133,2034,100):result=timer.update(1,1,t)
        self.assertEqual(result.left_current_ms,2000)
        result=timer.update(0,0,2066)
        self.assertEqual((result.count,result.long_count,result.last_duration_ms),(1,1,2033))

    def test_asymmetric_eyes_report_durations_and_overlap(self):
        timer=BinocularTimer()
        for t,l,r in ((0,0,0),(33,1,0),(66,1,1),(99,0,1),(132,0,0)):
            result=timer.update(l,r,t)
        self.assertEqual((result.count,result.last_left_ms,result.last_right_ms,result.last_overlap_ms,result.last_duration_ms),(1,66,66,33,99))

    def test_all_declared_boundary_cases(self):
        for name, (count, long_count, observations) in traces().items():
            with self.subTest(name=name):
                timer = BinocularTimer()
                for stamp, left, right in observations:
                    timer.update(left, right, stamp)
                self.assertEqual((timer.count, timer.long_count), (count, long_count))

    def test_repeated_time_rejected_and_missing_score_invalid(self):
        timer=BinocularTimer();timer.update(0,0,1)
        with self.assertRaises(ValueError):timer.update(1,1,1)
        result=timer.update(None,None,33)
        self.assertEqual(result.valid_mask,0)
        self.assertIsNone(quantize_score(float('nan')))

if __name__=='__main__':unittest.main()
