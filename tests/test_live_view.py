"""Same-input comparison and valid measurement windows for the presentation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'PC'))
from accelerator_demo import Frame, Inference, ObservedBlinkTracker, RollingOcular, eye_decision, infer_frames, infer_split_frame
from capture import EYE_CORNERS, LID_PAIRS, eye_readings, supported_closures
from developer_view import board_timing_sample, host_events
from jtag_link import KEY_CELLS, key_mask
from live_ocular import FatigueTrend, LiveAperture, closure_metrics
from live_view import LivePresentation, sticker_pose


class LiveViewTests(unittest.TestCase):
    def test_boundary_scan_maps_all_four_active_low_board_keys(self):
        unpressed = sum(1 << cell for cell in KEY_CELLS)
        self.assertEqual(key_mask(unpressed.to_bytes(77, "little").hex()), 0)
        for index, cell in enumerate(KEY_CELLS):
            pressed = unpressed ^ (1 << cell)
            self.assertEqual(key_mask(pressed.to_bytes(77, "little").hex()), 1 << index)

    def test_developer_trace_uses_actual_host_offsets_in_sorted_order(self):
        row = dict(capture_ns=0, roi_ready_ns=2_000_000, dispatch_ns=3_000_000,
                   cpu_start_ns=3_250_000, cpu_end_ns=4_700_000,
                   right_uart_start_ns=3_100_000, right_uart_write_ms=.4,
                   right_uart_reply_ns=38_000_000, join_ns=38_200_000)
        events = host_events(row)
        self.assertEqual([when for when, _, _ in events], [0, 2, 3, 3.1, 3.25, 3.5, 4.7, 38, 38.2])
        self.assertIn((3.5, "UART", "Right host write returns"), events)

    def test_developer_chart_uses_board_counters_and_observed_uart(self):
        row = dict(cpu_model_batch_ms=.4, right_compute_cycles=122368, right_uart_request_ms=40.0)
        self.assertEqual(board_timing_sample(row), (2.44736, 40.0))
        for field, value in (("stale", True), ("right_compute_cycles", None), ("error", "UART error")):
            self.assertEqual(board_timing_sample(dict(row, **{field: value})), (None, None))

    def test_live_mode_charts_choose_consistent_metrics(self):
        row = dict(cpu_model_batch_ms=.7, left_compute_cycles=122368, right_compute_cycles=122368,
                   fpga_kernel_batch_ms=4.89472, compared_eyes=2, fpga_request_batch_ms=34., pipeline_ms=63.)
        self.assertEqual(board_timing_sample(dict(row, run_mode=2)), (.7, 4.89472))
        self.assertEqual(board_timing_sample(dict(row, run_mode=3)), (34., 63.))
        self.assertEqual(board_timing_sample(dict(row, run_mode=4)), (4.89472, 34.))

    def test_fpga_camera_mode_runs_both_eye_crops_on_the_board(self):
        left = np.zeros((3, 32, 32), np.uint8)
        right = np.full_like(left, 255)
        frame = Frame(42, 100, (left, right))
        link = Mock()
        link.infer.side_effect = lambda eyes: [SimpleNamespace(eye=eye, logits=(0, 16384)) for eye in eyes]
        result = infer_frames([frame], cpu=None, link=link)
        eyes = link.infer.call_args.args[0]
        self.assertEqual([(eye.frame_id, eye.side) for eye in eyes], [(42, 0), (42, 1)])
        self.assertEqual(eye_decision(frame, result), (("CLOSED", "CLOSED"), 2))
        row = dict(exhibition=True, split_eyes=False, fpga_lanes=8, fatigue="FATIGUED")
        with patch('live_view.label') as draw:
            LivePresentation().render(replace(frame, preview=np.zeros((32, 48, 3), np.uint8)), row, 'P8')
        self.assertIn('Left eye  /  FPGA P8', [call.args[1] for call in draw.call_args_list])
        self.assertIn('Right eye  /  FPGA P8', [call.args[1] for call in draw.call_args_list])

    def test_both_eyelid_cues_can_correct_one_eye_without_overriding_missing_scores(self):
        image = np.zeros((100, 100, 3), np.uint8)
        landmarks = [SimpleNamespace(x=0, y=0)] * 468
        for offset, side in enumerate(("left", "right")):
            first, second = EYE_CORNERS[side]
            landmarks[first] = SimpleNamespace(x=.2 + .4 * offset, y=.5)
            landmarks[second] = SimpleNamespace(x=.4 + .4 * offset, y=.5)
            for upper, lower in LID_PAIRS[side]:
                landmarks[upper] = SimpleNamespace(x=.3 + .4 * offset, y=.5)
                distance = .05 if side == "left" else .0228
                landmarks[lower] = SimpleNamespace(x=.3 + .4 * offset, y=.5 + distance)
        left = SimpleNamespace(category_name="eyeBlinkLeft", score=.85)
        right = SimpleNamespace(category_name="eyeBlinkRight", score=.615)
        cues = supported_closures(eye_readings(image, landmarks, [left, right]))
        self.assertEqual(cues, (False, True))
        self.assertEqual(supported_closures(eye_readings(image, landmarks, [left])), (False, False))

        frame = Frame(4, 0, (None, None), supported_closures=cues)
        result = Inference({(4, 0): np.array([2., 0.]), (4, 1): np.array([2., 0.])})
        self.assertEqual(eye_decision(frame, result), (("OPEN", "CLOSED"), 1))
        self.assertEqual(eye_decision(frame, result, stale=True), (("UNAVAILABLE", "UNAVAILABLE"), None))
        del result.scores[4, 1]
        self.assertEqual(eye_decision(frame, result), (("OPEN", "UNAVAILABLE"), None))

    def test_exhibition_shows_both_results_and_missing_signal(self):
        frame = Frame(0, 0, (None, None), preview=np.zeros((32, 48, 3), np.uint8))
        cases = {"FATIGUED":"Fatigued", "NOT_FATIGUED":"Not fatigued",
                 "ACQUIRING":"Getting ready", "UNAVAILABLE":"Waiting for eyes"}
        for value, title in cases.items():
            with self.subTest(value=value), patch('live_view.label') as draw:
                row = dict(split_eyes=True, fpga_lanes=8, fatigue=value)
                LivePresentation().render(frame, row, 'CPU + FPGA P8')
                self.assertIn(title, [call.args[1] for call in draw.call_args_list])

    def test_exhibition_has_five_face_poses_and_formats_percentages(self):
        rows = (dict(fatigue="UNAVAILABLE"), dict(fatigue="ACQUIRING"), dict(fatigue="FATIGUED"),
                dict(fatigue="NOT_FATIGUED", closed_eyes=0), dict(fatigue="NOT_FATIGUED", closed_eyes=1))
        self.assertEqual(len({sticker_pose(row) for row in rows}), 5)
        frame = Frame(0, 0, (None, None), preview=np.zeros((32, 48, 3), np.uint8))
        with patch('live_view.label') as draw:
            LivePresentation().render(frame, dict(rows[2], split_eyes=True, perclos=.125,
                                                  fatigue_index=.70, fatigue_trend=.275), 'P8')
            labels = [call.args[1] for call in draw.call_args_list]
            self.assertIn('12.5%', labels)
            self.assertIn('27.5%', labels)
            self.assertNotIn('70.0%', labels)

    def test_p80_ignores_brief_blinks_and_eyemean_includes_partial_closure(self):
        depths = [(0, 0), (1, 1), (1, 1), (0, 0), (.3, .5), (1, 1),
                  (1, 1), (1, 1), (1, 1), (1, 1), (0, 0), None]
        samples = list(enumerate(depths))
        measured = closure_metrics(((i * 100, value) for i, value in samples), 0, 1100)
        self.assertEqual(measured, (1000, 500, 540))

    def test_live_aperture_requires_calibration_and_one_minute_of_coverage(self):
        monitor = LiveAperture()
        opened = (("OPEN", "OPEN"), ((.30, .1), (.30, .1)))
        closed = (("CLOSED", "CLOSED"), ((.1, .9), (.1, .9)))
        for stamp in range(0, 60100, 100):
            states, readings = closed if 1000 <= stamp < 2000 else opened
            result = monitor.update(stamp, readings, states)
            if stamp < 60000:
                self.assertIsNone(result['perclos'])
        self.assertAlmostEqual(result["perclos"], 1 / 60)
        self.assertAlmostEqual(result["fatigue_index"], 1 / 60)
        result = monitor.update(63000, (None, None), ("UNAVAILABLE", "UNAVAILABLE"))
        self.assertIsNone(result["perclos"])

    def test_exhibition_responds_to_sustained_closure_and_requires_recovery(self):
        monitor = RollingOcular(sampled_live=True, exhibit=True)
        results = {}
        for stamp in range(0, 30100, 100):
            eye = "CLOSED" if 3500 <= stamp <= 6500 or stamp == 25000 else "OPEN"
            if stamp == 6700:
                eye = "UNAVAILABLE"
            frame = Frame(stamp // 100, stamp * 1_000_000, (None, None))
            results[stamp] = monitor.update(frame, (eye, eye))["fatigue"]
        self.assertEqual(results[0], "ACQUIRING")
        self.assertEqual(results[3000], "NOT_FATIGUED")
        self.assertEqual(results[6400], "NOT_FATIGUED")
        self.assertEqual(results[6500], "FATIGUED")
        self.assertEqual(results[6600], "FATIGUED")
        self.assertEqual(results[6700], "UNAVAILABLE")
        self.assertEqual(results[25000], "FATIGUED")
        self.assertEqual(results[30000], "NOT_FATIGUED")

    def test_exhibition_uses_rolling_closure_fraction_for_repeated_closures(self):
        monitor = RollingOcular(sampled_live=True, exhibit=True)
        states_by_time = {}
        for stamp in range(0, 12100, 100):
            eye = "CLOSED" if stamp % 1500 < 500 else "OPEN"
            frame = Frame(stamp // 100, stamp * 1_000_000, (None, None))
            result = monitor.update(frame, (eye, eye))
            states_by_time[stamp] = result["fatigue"]
        self.assertAlmostEqual(result["closure_ms"], 0)
        self.assertEqual(states_by_time[8000], "NOT_FATIGUED")
        self.assertEqual(states_by_time[11900], "NOT_FATIGUED")
        self.assertEqual(result["fatigue"], "FATIGUED")

    def test_fatigue_trend_limits_slope_and_skips_unobserved_time(self):
        settings = RollingOcular(sampled_live=True, exhibit=True).exhibition
        trend = FatigueTrend(settings)
        self.assertEqual(trend.update(0, 0.0), 0.0)
        self.assertAlmostEqual(trend.update(100, 1.0), .001)
        self.assertAlmostEqual(trend.update(200, 1.0), .002)
        self.assertIsNone(trend.update(300, None))
        self.assertAlmostEqual(trend.update(2300, 1.0), .002)
        self.assertAlmostEqual(trend.update(2400, 1.0), .003)
        trend.reset()
        self.assertEqual(trend.update(0, 1.0), 1.0)
        self.assertAlmostEqual(trend.update(200, 0.0), .999)

    def test_split_overlaps_independent_eyes_and_preserves_identity(self):
        left=np.zeros((3,32,32),np.uint8)
        right=np.full_like(left,255)
        started, release=Event(),Event()
        def cpu_eye(images):
            np.testing.assert_array_equal(images,left[None])
            started.set()
            self.assertTrue(release.wait(2))
            return np.array([[4.,1.]]),0.01,1.8
        def board_eye(eyes):
            eye,=eyes
            self.assertEqual((eye.frame_id,eye.side),(17,1))
            np.testing.assert_array_equal(eye.pixels,right)
            self.assertTrue(started.wait(2))
            release.set()
            return [SimpleNamespace(logits=(0,32768))]
        with ThreadPoolExecutor(max_workers=1) as executor:
            cpu=SimpleNamespace(executor=executor,infer=cpu_eye)
            link=SimpleNamespace(infer=board_eye)
            for pair,sides in (((left,right),{0,1}),((left,None),{0}),((None,right),{1}),((None,None),set())):
                result=infer_split_frame(Frame(17,500,pair),cpu,link)
                self.assertEqual(set(result.scores),{(17,s) for s in sides})
                if 1 in sides:
                    np.testing.assert_array_equal(result.scores[(17,1)],[0.,2.])
                self.assertEqual(set(result.hardware),{(17,1)} if 1 in sides else set())

    def test_blink_requires_completed_cycle_and_continuity(self):
        tracker=ObservedBlinkTracker()
        for stamp,states in ((0,('OPEN','OPEN')),(100,('CLOSED','CLOSED')),(220,('OPEN','OPEN'))):
            result=tracker.update(stamp*1_000_000,states)
        self.assertEqual((result.count,result.long_count,result.last_duration_ms),(1,0,120))
        tracker.update(300_000_000,('CLOSED','CLOSED'))
        tracker.update(400_000_000,('UNAVAILABLE','UNAVAILABLE'))
        result=tracker.update(500_000_000,('OPEN','OPEN'))
        self.assertEqual(result.count,1)
        tracker.update(600_000_000,('CLOSED','CLOSED'))
        result=tracker.update(1_000_000_000,('OPEN','OPEN'))
        self.assertEqual(result.count,1)

    def test_long_closure_is_separate_from_short_blink(self):
        tracker=ObservedBlinkTracker()
        tracker.update(0,('OPEN','OPEN'))
        for stamp in (100,300,500,700):
            tracker.update(stamp*1_000_000,('CLOSED','CLOSED'))
        result=tracker.update(850_000_000,('OPEN','OPEN'))
        self.assertEqual((result.count,result.long_count,result.last_duration_ms),(1,1,750))

    def test_both_backends_receive_identical_valid_eye_tensors(self):
        pixels=np.arange(2*3*32*32,dtype=np.uint16).astype(np.uint8).reshape(2,3,32,32)
        original=pixels.copy()
        frame=Frame(42,900,(pixels[0],pixels[1]))
        cpu=Mock()
        cpu.infer.return_value=(np.array([[2.,1.],[1.,2.]]),.1,2.25)
        submitted=[]
        def run(eyes):
            submitted.extend(eyes)
            return [SimpleNamespace(eye=e,logits=(10,20)) for e in eyes]
        link=SimpleNamespace(infer=run)
        result=infer_frames([frame],cpu,link)
        np.testing.assert_array_equal(cpu.infer.call_args.args[0],np.stack([e.pixels for e in submitted]))
        np.testing.assert_array_equal(pixels,original)
        self.assertEqual([(e.frame_id,e.side) for e in submitted],[(42,0),(42,1)])
        self.assertEqual(result.cpu_model_ms,2.25)
        self.assertEqual(set(result.cpu_scores),set(result.hardware))
        self.assertGreaterEqual(result.fpga_request_ms,0)
        self.assertGreaterEqual(result.cpu_request_ms,0)

    def test_warmup_missing_eyes_and_stale_rows_do_not_bias_medians(self):
        view=LivePresentation()
        row=dict(compared_eyes=2,stale=False,error=None,cpu_model_batch_ms=1.,cpu_request_batch_ms=2.,
                 fpga_kernel_batch_ms=8.,fpga_request_batch_ms=70.)
        for i in range(3):
            view.update(dict(row,cpu_model_batch_ms=1000.),now=i)
        self.assertFalse(view.medians())
        view.update(row,now=3)
        view.update(dict(row,stale=True,cpu_model_batch_ms=1000.),now=4)
        view.update(dict(row,compared_eyes=1,cpu_model_batch_ms=1000.),now=5)
        self.assertEqual(len(view.samples),1)
        self.assertEqual(view.medians()['cpu_model_batch_ms'],1.)
        self.assertEqual(view.medians()['fpga_kernel_batch_ms'],8.)

    def test_drawing_boxes_does_not_modify_model_inputs_or_camera_frame(self):
        pixels=np.zeros((3,32,32),np.uint8)
        image=np.zeros((480,640,3),np.uint8)
        frame=Frame(1,1,(pixels,None),preview=image,boxes={'left':(100,100,160,130)})
        row=dict(left_state='OPEN',right_state='UNAVAILABLE',cpu_left_state='OPEN',cpu_right_state='UNAVAILABLE')
        rendered=LivePresentation().render(frame,row,'FPGA P4 fixed')
        self.assertEqual(rendered.shape,(820,1420,3))
        self.assertGreater(np.count_nonzero(rendered),0)
        self.assertEqual(np.count_nonzero(image),0)
        self.assertEqual(np.count_nonzero(pixels),0)
