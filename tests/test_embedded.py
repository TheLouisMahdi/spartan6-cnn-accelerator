"""Portable checks for the published embedded comparison."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from benchmark_embedded import FIXTURES, PAIRS, THESIS, compare, compare_fresh, digest, words
from fpga_host import Eye, PIXELS, REPLY, RESULT, encode_packet, eye_packets


class EmbeddedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((THESIS / 'embedded.json').read_text())

    def test_saved_comparison_and_join(self):
        result = compare(self.record['cpu'], self.record['link'], published=True)
        self.assertEqual(result, self.record['comparison'])
        self.assertEqual([r['closed_eyes'] for r in result['pairs']], [0, 2, 1, 0])

    def test_changed_cpu_wire_and_routed_inputs_are_rejected(self):
        changes = [(('cpu', 'cpu'), 'other CPU'), (('cpu', 'flags'), ['-O0']),
                   (('cpu', 'instruction_floor_per_eye'), [1, 2, 3, 4]),
                   (('link', 'clock_periods'), 1), (('link', 'result', 'side'), 0),
                   (('link', 'result', 'service_cycles'), 1),
                   (('link', 'design_sha256', 'generated/stream_p8_w0.hex'), 'changed'),
                   (('link', 'design_sha256', 'generated/stream_p8_b.hex'), 'changed'),
                   (('link', 'build_sha256'), 'other build')]
        for path, value in changes:
            with self.subTest(field=path):
                record = deepcopy(self.record)
                target = record
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    compare(record['cpu'], record['link'], published=True)

    def wire_example(self):
        cpu, wire = self.record['cpu'], self.record['link'].copy()
        crops = bytes(words(FIXTURES/'inputs.hex', 8))
        wire.update(design_variant='bounded_p8', inputs_sha256=cpu['inputs_sha256'],
                    expected_sha256=digest(FIXTURES/'expected.hex'), frames=[])
        for i,(left,right) in enumerate(PAIRS):
            stamp = 1_000_000_000 + 33_333_333*i
            seq = i+1
            eye = Eye(i,stamp,1,crops[right*PIXELS:(right+1)*PIXELS])
            opened, closed = cpu['scores'][right]
            cycles, active, service = 122368, 108440, 123908
            raw = REPLY.pack(0, int(closed>opened), i,stamp,1,closed,opened,cycles,active,service,cycles-active,1,0)
            reply = encode_packet(RESULT, seq, raw)
            elapsed = 34_161_310 + i*100_000
            wire['frames'].append(dict(frame_id=i, left_crop=left, right_crop=right, capture_ns=stamp, side=1, sequence=seq,
                logits=[opened,closed], compute_cycles=cycles, active_cycles=active, service_cycles=service, uart_errors=0,
                start_ns=1000, end_ns=1000+elapsed, elapsed_ns=elapsed, request_bytes=3109, reply_bytes=len(reply),
                request_sha256=hashlib.sha256(eye_packets(eye,seq)).hexdigest(),
                reply_sha256=hashlib.sha256(reply).hexdigest(), reply_hex=reply.hex()))
        return wire

    def test_fresh_join_uses_each_wire_time_and_no_saved_performance_record(self):
        wire = self.wire_example()
        with TemporaryDirectory() as temp:
            (Path(temp)/'implementation.json').write_bytes((THESIS/'implementation.json').read_bytes())
            with patch('benchmark_embedded.THESIS', Path(temp)):
                result = compare_fresh(self.record['cpu'], wire)
        self.assertEqual([r['closed_eyes'] for r in result['pairs']], [0,2,1,0])
        times = result['cpu_eye_floor_ms']
        cpu = sum(times[l]+times[r] for l,r in PAIRS)
        serial = sum(times[l] + frame['elapsed_ns']/1e6 for (l,_),frame in zip(PAIRS,wire['frames']))
        self.assertEqual(result['totals']['serial_model_speedup'], cpu/serial)
        self.assertEqual(result['min_cpu_floor_over_max_uart'], min(times)/(wire['frames'][-1]['elapsed_ns']/1e6))

    def test_fresh_join_rejects_missing_or_inconsistent_frame(self):
        for key, value in [('right_crop',0), ('logits',[0,0]), ('request_sha256','bad'), ('elapsed_ns',1),
                           ('sequence',0), ('reply_hex','00'*59), ('missing',None), ('bad_crc',None)]:
            wire = self.wire_example()
            frame = wire['frames'][0]
            if key=='missing':
                wire['frames'].pop()
            elif key=='bad_crc':
                data = bytearray.fromhex(frame['reply_hex'])
                data[-1] ^= 1
                frame.update(reply_hex=data.hex(), reply_sha256=hashlib.sha256(data).hexdigest())
            else:
                frame[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare_fresh(self.record['cpu'], wire)


if __name__ == '__main__':
    unittest.main()
