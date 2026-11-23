"""Bounded, acknowledged OMZ eye stream over the AX309 UART."""
from collections import deque
from dataclasses import dataclass
import secrets
import struct
import time
import hashlib

from fpga_host import FPGAClient, PacketReader, encode_packet
from pretrained_eye import read_model

CLOCK_HZ = 50_000_000
BAUD = 1_000_000
MODEL_ID = int(hashlib.sha256(read_model()).hexdigest()[:8],16)
PIXELS = 3072
HALF = PIXELS // 2
MASK = 0xFFFFFFFF
HELLO, FIRST, SECOND = 0x30, 0x31, 0x32
CAPS, RESULT, REJECT = 0xB0, 0xB2, 0xBF
CAPABILITY = struct.Struct("<BBBBIIHH")
META = struct.Struct("<IQB")
REPLY = struct.Struct("<BBIQBiiIIIIII")
EYE_TX_BYTES = PIXELS + META.size + 24
EYE_RX_BYTES = REPLY.size + 12


class LinkError(RuntimeError):
    """Hardware unavailable, incompatible, or rejected in-flight data."""


@dataclass(frozen=True)
class Eye:
    frame_id: int
    capture_ns: int
    side: int
    pixels: object

    def raw(self):
        data = self.pixels.tobytes(order="C")
        if (self.side not in (0, 1) or not 0 <= self.frame_id <= MASK
                or not 0 <= self.capture_ns < 2**64
                or self.pixels.shape != (3, 32, 32) or self.pixels.dtype.name != "uint8"):
            raise ValueError("Expected frame uint32, time uint64, side 0/1 and BGR uint8 CHW32")
        return data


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


def eye_packets(eye, sequence):
    data = eye.raw()
    prefix = META.pack(eye.frame_id, eye.capture_ns, eye.side)
    return encode_packet(FIRST, sequence, prefix + data[:HALF]) + encode_packet(SECOND, sequence, data[HALF:])


def decode_eye(payload, eye, count):
    if len(payload) != REPLY.size:
        raise LinkError("Unexpected eye result length")
    status, decision, frame, stamp, side, closed, opened, cycles, active, service, stalls, samples, errors = REPLY.unpack(payload)
    if status or (frame, stamp, side) != (eye.frame_id, eye.capture_ns, eye.side) or samples != count:
        raise LinkError("Wrong FPGA result identity, status, or completion counter")
    if decision != int(closed > opened) or not 0 < active <= cycles <= service or stalls != cycles - active:
        raise LinkError("Invalid FPGA class or timing counters")
    return (opened, closed), cycles, active, service, stalls, errors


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
                                           write_ns/1e6, wait_ns/1e6, (arrived-started)/1e6, arrived))
            if self.inbox:
                raise LinkError("Unexpected extra FPGA result after batch")
        except Exception:
            self.connected = False
            raise
        self.sequence = encoded[-1][1]
        return results


class LegacyLink:
    """Same ROI bytes through the preserved stop-and-wait P1/P2 baseline."""
    def __init__(self, port, lanes):
        self.client = FPGAClient(port, BAUD, timeout=0.75)
        self.lanes = lanes
        try:
            info = self.client.ping()
            if info["method_id"] != 4 or not info["model_loaded"] or info["fingerprint"] != MODEL_ID:
                raise LinkError("Expected the original OMZ UART bitstream")
        except Exception:
            self.close()
            raise

    def close(self):
        self.client.close()

    def infer(self, eyes):
        result = []
        for eye in eyes:
            raw = eye.raw()
            start = time.perf_counter_ns()
            for offset in range(0, len(raw), 1024):
                self.client.request(0x20, struct.pack("<H", offset) + raw[offset:offset+1024])
            payload, _ = self.client.request(0x21)
            end = time.perf_counter_ns()
            if len(payload) != 17:
                raise LinkError("Legacy OMZ returned the wrong result length")
            closed, opened, cycles, fingerprint = struct.unpack_from("<iiII", payload, 1)
            expected_cycles = {1: 731676, 2: 367739}
            if fingerprint != MODEL_ID:
                raise LinkError("Legacy model ID mismatch")
            # The original ping does not report lanes. Validate against the exact
            # cycle signature from the unchanged baseline FSM before labeling data.
            if cycles != expected_cycles[self.lanes]:
                raise LinkError(f"Legacy P{self.lanes} timing signature mismatch ({cycles} cycles)")
            result.append(HardwareEye(eye, self.client.sequence, (opened, closed), cycles,
                                      None, None, None, None,
                                      None, (end-start)/1e6, end))
        return result
