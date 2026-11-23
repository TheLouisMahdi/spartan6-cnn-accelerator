"""Persistent Xilinx Platform Cable session for the Spartan-6 USER1 CNN."""
from collections import deque
from pathlib import Path
from queue import Empty, Queue
import secrets
import struct
import subprocess
from threading import Thread
from time import perf_counter, perf_counter_ns

from accelerator_link import HardwareEye, MODEL_ID
from fpga_host import LinkError, MASK, crc16

ROOT = Path(__file__).resolve().parents[1]
XSDB = Path("C:/Xilinx/Vivado/2023.2/bin/xsdb.bat")
PAYLOAD = struct.Struct("<BBBBIIBiiIII")
REQUEST_BYTES = 3084
REPLY_BYTES = PAYLOAD.size + 2
# Input cells for C3, D3, E4 and E3 in xc6slx9_ftg256.bsd.
KEY_CELLS = (185, 179, 149, 146)


def eye_scan(eye, sequence):
    data = struct.pack("<BIIB", 0xA6, sequence, eye.frame_id, eye.side) + eye.raw()
    return data + struct.pack("<H", crc16(data))


def scan_reply(text):
    try:
        data = bytes.fromhex(text)
    except ValueError as exc:
        raise LinkError("Invalid JTAG response encoding") from exc
    if len(data) != REPLY_BYTES or int.from_bytes(data[-2:], "little") != crc16(data[:-2]):
        raise LinkError("USER1 reply CRC or size mismatch. Check the JTAG bitstream.")
    magic, version, status, lanes, sequence, frame, side, opened, closed, cycles, active, model = PAYLOAD.unpack(data[:-2])
    if (magic, version, lanes, model) != (0xD3, 1, 8, MODEL_ID):
        raise LinkError("Unexpected JTAG firmware, lanes or model fingerprint.")
    return status, sequence, frame, side, (opened, closed), cycles, active


def key_mask(text):
    try:
        data = bytes.fromhex(text)
    except ValueError as exc:
        raise LinkError("Invalid JTAG SAMPLE encoding") from exc
    if len(data) != 77:
        raise LinkError("Unexpected length for the XC6SLX9 boundary register.")
    sampled = int.from_bytes(data, "little")
    return sum((not (sampled & (1 << cell))) << key for key, cell in enumerate(KEY_CELLS))


class JtagLink:
    def __init__(self, frequency=12_000_000, *, xsdb=XSDB):
        self.lines = Queue()
        self.diagnostics = deque(maxlen=6)
        self.lanes = 8
        self.sequence = secrets.randbits(32)
        self.process = subprocess.Popen(
            [str(xsdb), str(ROOT / "FPGA/jtag_session.tcl"), str(frequency)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=subprocess.CREATE_NO_WINDOW)
        self.reader = Thread(target=self.read_lines, daemon=True)
        self.reader.start()
        try:
            tck, idle = self.receive("READY", 12)
            self.frequency = int(tck)
            scan_reply(idle)
        except Exception:
            self.close()
            raise

    def read_lines(self):
        with self.process.stdout:
            for line in self.process.stdout:
                self.lines.put(line.strip())
        self.lines.put(None)

    def receive(self, kind, timeout):
        deadline = perf_counter() + timeout
        while perf_counter() < deadline:
            try:
                reply = self.lines.get(timeout=max(0, deadline - perf_counter()))
            except Empty:
                break
            if reply is None:
                break
            tag, _, data = reply.partition(" ")
            if tag == kind:
                return data.split()
            if tag == "ERROR":
                raise LinkError(data)
            self.diagnostics.append(reply)
        raise LinkError("XSDB did not return " + kind + ". " + " ".join(self.diagnostics))

    def close(self):
        with self.process.stdin as pipe:
            if self.process.poll() is None:
                try:
                    pipe.write("CLOSE\n")
                    pipe.flush()
                except OSError:
                    pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=3)

    def keys(self):
        self.process.stdin.write("KEYS\n")
        self.process.stdin.flush()
        reply, = self.receive("KEYS", 2)
        return key_mask(reply)

    def infer(self, eyes):
        replies = []
        for eye in eyes:
            self.sequence = (self.sequence + 1) & MASK
            data = eye_scan(eye, self.sequence).hex()
            begin = perf_counter_ns()
            self.process.stdin.write(data + "\n")
            self.process.stdin.flush()
            upload, session, reply = self.receive("EYE", 2)
            arrived = perf_counter_ns()
            status, sequence, frame, side, logits, cycles, active = scan_reply(reply)
            if status == 2 and (sequence, frame, side) == (self.sequence, eye.frame_id, eye.side):
                raise LinkError(f"JTAG pixel checksum changed during board load ({logits[0]:04x} vs {logits[1]:04x}).")
            if (status, sequence, frame, side) != (1, self.sequence, eye.frame_id, eye.side) or not 0 < active <= cycles:
                raise LinkError("JTAG reply did not match the submitted eye.")
            upload_ms, session_ms = int(upload)/1000, int(session)/1000
            replies.append(HardwareEye(eye, sequence, logits, cycles, active, None, cycles-active,
                                       upload_ms, session_ms-upload_ms, (arrived-begin)/1e6, arrived,
                                       started_ns=begin))
        return replies
