"""Same-input comparison and valid measurement windows for the presentation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'PC'))
from accelerator_demo import Frame, ObservedBlinkTracker, infer_frames, infer_split_frame
from live_view import LivePresentation


class LiveViewTests(unittest.TestCase):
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
