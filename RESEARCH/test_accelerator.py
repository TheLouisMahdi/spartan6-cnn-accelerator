"""Permanent software regressions; the serial double is scoped to protocol tests."""
from collections import deque
from pathlib import Path
from queue import Empty
import hashlib
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"PC"))
from accelerator_demo import FIXTURE, Frame, RollingOcular, collect_batch, infer_frames, read_rois, replay_batches
from accelerator_link import (CAPABILITY, EYE_RX_BYTES, EYE_TX_BYTES, FIRST, HELLO, META, MODEL_ID, REPLY, RESULT,
                              SECOND, Eye, LinkError, StreamLink, decode_eye, eye_packets)
from accelerator_model import FixedReference, NativeCPU, state, verify_assets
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
    def test_asset_hashes_and_exact_full_network(self):
        self.assertEqual(verify_assets()[:8],"4daa1000")
        directory=FIXTURE.parent
        for name,sha in json.loads((directory/"hashes.json").read_text()).items():
            self.assertEqual(hashlib.sha256((directory/name).read_bytes()).hexdigest(),sha)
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


if __name__=="__main__":
    unittest.main()
