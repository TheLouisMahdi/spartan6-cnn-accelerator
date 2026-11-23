"""Packet framing shared by the AX309 UART host and simulation."""

from binascii import crc_hqx
from dataclasses import dataclass
import struct


MAGIC = b"\xa5\x5a"


def crc16(data):
    return crc_hqx(data, 0xFFFF)


def encode_packet(kind, sequence, payload=b""):
    if len(payload) > 2048:
        raise ValueError("Packet payload exceeds 2048 bytes")
    body = struct.pack("<BBIH", 1, kind, sequence, len(payload)) + payload
    return MAGIC + body + struct.pack("<H", crc16(body))


class PacketReader:
    """Incremental parser; reject CRC/length/version failures and search again."""

    def __init__(self):
        self.pending = bytearray()
        self.bad_packets = 0

    def feed(self, data):
        self.pending.extend(data)
        packets = []
        while True:
            start = self.pending.find(MAGIC)
            if start < 0:
                self.pending[:] = self.pending[-1:] if self.pending[-1:] == MAGIC[:1] else b""
                break
            del self.pending[:start]
            if len(self.pending) < 10:
                break
            version, kind, sequence, length = struct.unpack_from("<BBIH", self.pending, 2)
            if version != 1 or length > 2048:
                self.bad_packets += 1
                del self.pending[0]
                continue
            size = 12 + length
            if len(self.pending) < size:
                break
            expected = struct.unpack_from("<H", self.pending, size - 2)[0]
            if crc16(self.pending[2:size - 2]) != expected:
                self.bad_packets += 1
                del self.pending[0]
                continue
            packets.append((kind, sequence, bytes(self.pending[10:size - 2])))
            del self.pending[:size]
        return packets


CLOCK_HZ = 50_000_000
BAUD = 1_000_000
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
        if self.side not in (0, 1) or not 0 <= self.frame_id <= MASK or not 0 <= self.capture_ns < 2**64:
            raise ValueError("Invalid eye identity")
        if isinstance(self.pixels, bytes):
            if len(self.pixels) != PIXELS:
                raise ValueError("Expected 3072 raw BGR bytes")
            return self.pixels
        if self.pixels.shape != (3, 32, 32) or self.pixels.dtype.name != "uint8":
            raise ValueError("Expected frame uint32, time uint64, side 0/1 and BGR uint8 CHW32")
        return self.pixels.tobytes(order="C")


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
