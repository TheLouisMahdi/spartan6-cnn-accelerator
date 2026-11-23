"""Permanent software regressions; the serial double is scoped to protocol tests."""
from collections import deque
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import json
import sys
import unittest
from unittest.mock import patch, Mock, MagicMock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"PC"))
from accelerator_demo import FIXTURE, Frame, ImageSource, LiveSource, RollingOcular, collect_batch, infer_frames, read_rois, replay_batches
from accelerator_link import (CAPABILITY, EYE_RX_BYTES, EYE_TX_BYTES, FIRST, HELLO, META, MODEL_ID, REPLY, RESULT,
                              SECOND, Eye, LinkError, StreamLink, decode_eye, eye_packets)
from accelerator_model import FixedReference, NativeCPU, state, verify_assets
from accelerator_bench import CURRENT_COUNTERS, FixtureRTL, compare_pairs
from fpga_host import PacketReader, crc16, encode_packet


class SerialDouble:
    def __init__(self, *args, **kwargs):
        self.pending = bytearray()
        self.reader = PacketReader()
        self.count = 0
        self.written_before_read = []
        self.outstanding = 0
        self.credit = 0
        self.closed = False
        self.mode = None
        self.reply_sizes = deque()

    @property
    def in_waiting(self):
        return len(self.pending)

    def reset_input_buffer(self):
        self.pending.clear()
        self.reply_sizes.clear()

    def close(self):
        self.closed = True

    def write(self, wire):
        packets = self.reader.feed(wire)
        if len(packets)==1:
            kind,sequence,payload = packets[0]
            if kind!=HELLO or payload:
                raise AssertionError("Invalid HELLO from host")
            self.count = 0
            self.outstanding = 0
            lanes = 2 if self.mode=="capability" else 4
            self.pending.extend(encode_packet(0xB0,sequence,CAPABILITY.pack(0,2,lanes,2,MODEL_ID,50000000,3072,0)))
            return len(wire)
        if len(packets)!=2:
            raise AssertionError("Client did not submit both fragments")
        (a,seq,first),(b,seq2,last) = packets
        if (a,b,seq)==(FIRST,SECOND,seq2) and len(first)==1549 and len(last)==1536:
            frame,stamp,side = META.unpack(first[:META.size])
        else:
            raise AssertionError("Bad eye fragments")
        self.count += 1
        self.outstanding += 1
        self.credit=max(self.credit,self.outstanding)
        outseq=(seq-1)&0xFFFFFFFF if self.mode=="late" else seq
        if self.mode!="missing":
            msg=bytearray(encode_packet(RESULT,outseq,REPLY.pack(0,0,frame,stamp,side,-3,4,10,8,12,2,self.count,0)))
            if self.mode=="crc":
                msg[-1] ^= 1
            if self.mode=="duplicate":
                msg*=2
            self.pending.extend(msg)
            self.reply_sizes.append(len(msg))
        return len(wire)

    def read(self, size):
        # Partial reads ensure parser persists across arbitrary host chunking.
        size=min(size,17,len(self.pending))
        out=bytes(self.pending[:size])
        del self.pending[:size]
        consumed=size
        while consumed and self.reply_sizes:
            remaining=self.reply_sizes.popleft()
            if consumed<remaining:
                self.reply_sizes.appendleft(remaining-consumed)
                break
            consumed-=remaining
            self.outstanding-=1
        return out


def record(i):
    return Eye(0xFF110200+i//2,0x0102030405060708+i//2,i%2,np.full((3,32,32),i,np.uint8))


class WireTests(unittest.TestCase):
    def test_wire_envelope_crc_and_sizes(self):
        self.assertEqual(crc16(b"123456789"),0x29B1)
        eye=record(1)
        wire=eye_packets(eye,0xabcdef01)
        self.assertEqual((len(wire),EYE_TX_BYTES,EYE_RX_BYTES),(3109,3109,59))
        reader=PacketReader()
        found=[p for i in range(0,len(wire),31) for p in reader.feed(wire[i:i+31])]
        self.assertEqual(found[0],(FIRST,0xabcdef01,META.pack(eye.frame_id,eye.capture_ns,1)+b"\1"*1536))
        self.assertEqual(found[1],(SECOND,0xabcdef01,b"\1"*1536))
        self.assertEqual(reader.bad_packets,0)
        too_big=bytes.fromhex("a55a0131000000000108")
        self.assertEqual(reader.feed(too_big+encode_packet(HELLO,3)),[(HELLO,3,b"")])
        self.assertEqual(reader.bad_packets,1)

    def test_decode_guards_identity_status_and_time(self):
        eye=record(0)
        fields=[0,1,eye.frame_id,eye.capture_ns,eye.side,2,1,12,8,16,4,1,0]
        self.assertEqual(decode_eye(REPLY.pack(*fields),eye,1)[0],(1,2))
        for at in (0,1,2,3,4,7,9,10,11):
            changed=fields.copy()
            changed[at] ^= 1 if at!=9 else 16
            with self.subTest(at=at), self.assertRaises(LinkError):
                decode_eye(REPLY.pack(*changed),eye,1)

    def test_credit_wrap_order_and_serial_equivalence(self):
        for window in (1,2):
            with patch("accelerator_link.secrets.randbits",return_value=0xfffffffe):
                client=StreamLink("TEST",window=window,serial_factory=SerialDouble)
            try:
                replies=client.infer([record(i) for i in range(7)])
                self.assertEqual([result.sequence for result in replies],[0xffffffff,0,1,2,3,4,5])
                self.assertEqual([result.logits for result in replies],[(4,-3)]*7)
                self.assertEqual(client.serial.credit,window)
                self.assertEqual(client.infer([record(7)])[0].sequence,6)
            finally:
                client.close()

    def test_recovery_after_late_duplicate_missing_and_crc(self):
        for mode in ("late","duplicate","missing","crc"):
            with self.subTest(mode=mode):
                client=StreamLink("TEST",timeout=.1,serial_factory=SerialDouble)
                try:
                    client.serial.mode=mode
                    with self.assertRaises(LinkError):
                        client.infer([record(0),record(1)])
                    with self.assertRaises(LinkError):
                        client.infer([record(2)])
                    client.serial.mode=None
                    client.hello()
                    self.assertEqual(len(client.infer([record(0)])),1)
                finally:
                    client.close()

    def test_invalid_board_and_duplicate_input_never_run(self):
        serial=SerialDouble()
        serial.mode="capability"
        with self.assertRaises(LinkError):
            StreamLink("TEST",serial_factory=lambda *a,**k:serial)
        self.assertTrue(serial.closed)
        client=StreamLink("TEST",serial_factory=SerialDouble)
        try:
            with self.assertRaises(ValueError):
                client.infer([record(0),record(0)])
            self.assertEqual(client.serial.count,0)
        finally:
            client.close()


class ApplicationTests(unittest.TestCase):
    def test_fixture_replay_reports_only_functional_results_and_rejects_changed_cycles(self):
        fixture = ROOT / "tests/fixtures"
        model = verify_assets()
        files = {"rtl_sha256": ROOT/"FPGA/rtl/stream_cnn.v", "inputs_sha256": fixture/"inputs.hex",
                 "expected_sha256": fixture/"expected.hex"}
        golden = np.loadtxt(files["expected_sha256"], dtype=np.uint32, converters=lambda x: int(x, 16))
        scores = golden.view(np.int32).reshape(4, -1)[:, -2:][:, ::-1].tolist()
        cycles, active = CURRENT_COUNTERS[8]
        lane = dict(cycles_per_eye=cycles, active_cycles=active, scores=scores)
        record = dict(source="rtl_simulation", clock_hz=50_000_000, model_sha256=model, lanes={"8": lane},
                      **{key: hashlib.sha256(file.read_bytes()).hexdigest() for key, file in files.items()})
        with TemporaryDirectory() as directory:
            path = Path(directory)/"kernel.json"
            path.write_text(json.dumps(record))
            link = FixtureRTL(path, 8, model)
            rows = []
            result = compare_pairs(SimpleNamespace(warmup=0, iterations=1), read_rois(FIXTURE),
                                   NativeCPU(1), FixedReference(), link, rows)
            self.assertEqual(result["status"], "PASS")
            self.assertIsNone(result["physical_hybrid_pair_ms"])
            self.assertIsNone(result["measured_speedup"])
            replay = [r for r in rows if r["backend"] == "cpu_rtl_replay"]
            self.assertEqual([r["closed_eyes"] for r in replay], [0, 2, 1, 0])
            self.assertTrue(all("elapsed_ms" not in r for r in replay))
            for changed in (dict(cycles_per_eye=1), dict(active_cycles=active+1)):
                record["lanes"]["8"] = {**lane, **changed}
                path.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "cycle"):
                    FixtureRTL(path, 8, model)

    def test_native_split_joins_each_eye_and_withholds_speed_on_a_wrong_score(self):
        frames = read_rois(FIXTURE)
        cpu, fixed = NativeCPU(1), FixedReference()
        args = SimpleNamespace(warmup=0, iterations=1)
        offset = 0

        def infer(eyes):
            eye, = eyes
            self.assertEqual(eye.side, 1)
            logits = fixed.logits(eye.pixels[None])[0].copy()
            logits[0] += offset
            return [SimpleNamespace(logits=logits, compute_cycles=199041)]

        link = SimpleNamespace(infer=infer)
        for offset in (0, 1):
            rows = []
            report = compare_pairs(args, frames, cpu, fixed, link, rows)
            self.assertEqual(report["incomplete_frames_skipped"], 3)
            self.assertEqual(len(rows), 8)
            for row in rows:
                self.assertEqual(row["closed_eyes"], (row["left"], row["right"]).count("CLOSED"))
            self.assertEqual(report["right_fpga_logit_mismatches"], 4 if offset else 0)
            self.assertEqual(report["measured_speedup"] is None, bool(offset))

    def test_asset_hashes_and_exact_full_network(self):
        self.assertEqual(verify_assets()[:8],"4daa1000")
        directory=ROOT / "tests/fixtures"
        for name,sha in json.loads((directory/"hashes.json").read_text()).items():
            path = FIXTURE if name == FIXTURE.name else directory/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),sha)
        images=np.array([int(x,16) for x in (directory/"inputs.hex").read_text().split()],np.uint8).reshape(4,3,32,32)
        output=np.array([int(x,16) for x in (directory/"expected.hex").read_text().split()],np.uint32).view(np.int32).reshape(4,-1)
        actual=np.concatenate([v.reshape(4,-1) for v in FixedReference().layers(images)],axis=1)
        np.testing.assert_array_equal(actual,output)

    def test_offline_native_cpu_without_hardware_and_batched_equivalence(self):
        frames=read_rois(FIXTURE)
        cpu=NativeCPU(1)
        with patch("accelerator_demo.StreamLink",side_effect=AssertionError("CPU opened UART")):
            first=infer_frames(frames[:4],cpu,None)
            singles={key:score for frame in frames[:4] for key,score in infer_frames([frame],cpu,None).scores.items()}
        self.assertEqual(set(first.scores),set(singles))
        for key in singles:
            np.testing.assert_allclose(first.scores[key],singles[key],atol=2e-5,rtol=2e-5)
        self.assertEqual([len(batch) for batch in replay_batches(frames,4)],[4,3])
        self.assertFalse(infer_frames([frames[4]],cpu,None).scores)

    def test_capture_deadline_and_validity_breaks(self):
        calls=[]
        first=Frame(10,1_000_000_000,(None,None),ready_ns=3_000_000_000)

        def receive(wait):
            calls.append(wait)
            raise Empty

        self.assertEqual(collect_batch(first,receive,4,.03,clock=lambda:3.02),[first])
        self.assertAlmostEqual(calls[0],.01)
        self.assertEqual(collect_batch(first,receive,4,.03,clock=lambda:5),[first])
        self.assertEqual(len(calls),1)
        tracker=RollingOcular()
        base=100_000_000_000_000
        status=("OPEN","CLOSED","CLOSED","OPEN")
        for i,(ns,s) in enumerate(zip((0,60,120,180),status)):
            report=tracker.update(Frame(i,base+ns*1_000_000,(None,None)),(s,s))
        self.assertAlmostEqual(report["closed_fraction"],2/3)
        self.assertEqual(report["window_blinks"],1)
        report=tracker.update(Frame(5,base+240_000_000,(None,None)),("UNAVAILABLE","CLOSED"))
        self.assertAlmostEqual(report["coverage"],.75)
        self.assertEqual(report["alert"],"UNKNOWN")
        self.assertEqual(state((.02,.01),.05),"UNAVAILABLE")
        self.assertEqual(state((0,0)),"OPEN")

    def test_live_coverage_uses_capture_time_for_skipped_frame_ids(self):
        monitor = RollingOcular(sampled_live=True)
        eyes = ("OPEN", "OPEN")
        monitor.update(Frame(0, 0, (None, None)), eyes)
        sample = monitor.update(Frame(2, 100_000_000, (None, None)), eyes)
        self.assertEqual(sample["coverage"], 1)
        missed = monitor.update(Frame(6, 401_000_000, (None, None)), eyes)
        self.assertAlmostEqual(missed["coverage"], 100 / 401)
        self.assertEqual(missed["alert"], "UNKNOWN")

    def test_camera_sources_use_square_crops_by_default(self):
        self.assertTrue(ImageSource(camera=0).square_roi)
        self.assertTrue(ImageSource(camera_url="http://example.invalid/video").square_roi)
        self.assertFalse(ImageSource(video=Path("recording.mp4")).square_roi)
        self.assertTrue(ImageSource(video=Path("recording.mp4"), square_roi=True).square_roi)

    def test_camera_uses_qpc_when_windows_tick_clock_repeats(self):
        camera=Mock()
        camera.isOpened.return_value=True
        camera.read.return_value=(True,np.zeros((32,32,3),np.uint8))
        mp, vision = MagicMock(), MagicMock()
        factory = vision.FaceLandmarker.create_from_options
        modules = {'mediapipe': mp, 'mediapipe.tasks.python': SimpleNamespace(vision=vision)}
        with patch('accelerator_demo.cv2.VideoCapture',return_value=camera), \
             patch.dict(sys.modules, modules), patch('capture.MODEL_PATH', Mock()), \
             patch('accelerator_demo.time.monotonic_ns',return_value=0), \
             patch('accelerator_demo.time.perf_counter_ns',side_effect=[100_000_000,101_000_000,102_000_000,103_000_000]):
            factory.return_value.__enter__.return_value.detect_for_video.return_value.face_landmarks=[]
            frames=ImageSource(camera=0).frames()
            first,second=next(frames),next(frames)
            frames.close()
        self.assertEqual((first.capture_ns,second.capture_ns),(100_000_000,102_000_000))
        camera.release.assert_called_once()

    def test_live_queue_keeps_the_latest_frame(self):
        source=Mock()
        source.frames.return_value=iter([Frame(i,i+1,(None,None)) for i in range(3)])
        live=LiveSource(source)
        live.produce()
        self.assertEqual(live.pending.get_nowait().id,2)
        self.assertEqual(live.dropped,2)


if __name__=="__main__":
    unittest.main()
