"""Bounded, acknowledged OMZ eye stream over the AX309 UART."""
from collections import deque
from dataclasses import dataclass
import secrets
import time
import hashlib

from fpga_host import (BAUD, CAPS, CAPABILITY, CLOCK_HZ, EYE_RX_BYTES, EYE_TX_BYTES, FIRST, HALF, HELLO,
                       MASK, META, PIXELS, REJECT, REPLY, RESULT, SECOND, Eye, LinkError, PacketReader,
                       decode_eye, encode_packet, eye_packets)
from pretrained_eye import read_model

MODEL_ID = int(hashlib.sha256(read_model()).hexdigest()[:8],16)


@dataclass(frozen=True)
class HardwareEye:
    eye: Eye
    sequence: int
    logits: tuple
    compute_cycles: int
    active_cycles: int | None
    service_cycles: int | None
    stall_cycles: int | None
    write_ms: float | None
    read_wait_ms: float | None
    request_ms: float
    received_ns: int
    started_ns: int | None = None


class StreamLink:
    def __init__(self, port, timeout=0.75, window=2, *, serial_factory=None):
        if not port or not 0.1 <= timeout <= 5 or window not in (1, 2):
            raise ValueError("Supply a COM port, timeout in [0.1,5] s and credit window 1 or 2")
        if serial_factory is None:
            import serial
            serial_factory = serial.Serial
        self.serial = serial_factory(port, BAUD, timeout=0.008, write_timeout=timeout)
        self.timeout_ns = int(timeout * 1e9)
        self.window = window
        self.reader = PacketReader()
        self.inbox = deque()
        self.connected = False
        try:
            self.hello()
        except Exception:
            self.serial.close()
            raise

    def close(self):
        self.connected = False
        self.serial.close()

    def write(self, data):
        if self.serial.write(data) != len(data):
            raise LinkError("UART write was incomplete")

    def receive(self, deadline):
        wait_ns = 0
        while time.perf_counter_ns() < deadline:
            if self.inbox:
                return self.inbox.popleft(), wait_ns
            t0 = time.perf_counter_ns()
            data = self.serial.read(max(1, min(self.serial.in_waiting, 4096)))
            wait_ns += time.perf_counter_ns() - t0
            failures = self.reader.bad_packets
            self.inbox.extend(self.reader.feed(data))
            if self.reader.bad_packets != failures:
                raise LinkError("Invalid FPGA UART response framing, length, or CRC")
        raise LinkError("FPGA response deadline expired. Check COM port and programmed variant.")

    def hello(self):
        self.connected = False
        self.serial.reset_input_buffer()
        self.reader = PacketReader()
        self.inbox.clear()
        self.sequence = secrets.randbits(32)
        self.write(encode_packet(HELLO, self.sequence))
        deadline = time.perf_counter_ns() + self.timeout_ns
        # Results from an interrupted previous process are stale during negotiation.
        while True:
            (kind, sequence, payload), _ = self.receive(deadline)
            if sequence == self.sequence:
                break
        if kind != CAPS or len(payload) != CAPABILITY.size:
            raise LinkError("Incompatible firmware. Program a stream P4 or P8 build.")
        status, version, self.lanes, credit, model, clock, size, reserved = CAPABILITY.unpack(payload)
        if (status or version != 2 or self.lanes not in (4, 8) or credit != 2
                or model != MODEL_ID or clock != CLOCK_HZ or size != PIXELS or reserved):
            raise LinkError("FPGA capability, clock, or model fingerprint mismatch")
        self.count = 0
        self.last_errors = None
        self.connected = True

    def infer(self, eyes):
        if not self.connected:
            raise LinkError("Link unavailable. Open a fresh session before submitting eyes.")
        if not 1 <= len(eyes) <= 8 or len({(e.frame_id, e.side) for e in eyes}) != len(eyes):
            raise ValueError("Submit one to eight distinct frame/side records")
        first_sequence = self.sequence
        # Pre-encode a bounded batch before sending anything. Later validation failures
        # cannot leave a partially sent batch behind.
        encoded = []
        for i, eye in enumerate(eyes, 1):
            sequence = (first_sequence + i) & MASK
            encoded.append((eye, sequence, eye_packets(eye, sequence)))
        inflight = deque()
        submitted = 0
        results = []
        try:
            while len(results) < len(eyes):
                while submitted < len(encoded) and len(inflight) < self.window:
                    eye, sequence, wire = encoded[submitted]
                    started = time.perf_counter_ns()
                    self.write(wire)
                    inflight.append((eye, sequence, started, time.perf_counter_ns() - started))
                    submitted += 1
                eye, expected, started, write_ns = inflight.popleft()
                (kind, sequence, payload), wait_ns = self.receive(started + self.timeout_ns)
                arrived = time.perf_counter_ns()
                if kind != RESULT or sequence != expected:
                    raise LinkError(f"Unexpected or rejected eye sequence {sequence}; expected {expected} (0x{kind:02x})")
                self.count = (self.count + 1) & MASK
                logits, cycles, active, service, stalls, errors = decode_eye(payload, eye, self.count)
                if self.last_errors is not None and errors != self.last_errors:
                    raise LinkError("Board reported additional UART receive errors")
                self.last_errors = errors
                results.append(HardwareEye(eye, sequence, logits, cycles, active, service, stalls,
                                           write_ns/1e6, wait_ns/1e6, (arrived-started)/1e6, arrived,
                                           started_ns=started))
            if self.inbox:
                raise LinkError("Unexpected extra FPGA result after batch")
        except Exception:
            self.connected = False
            raise
        self.sequence = encoded[-1][1]
        return results
