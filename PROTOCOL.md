# Stream protocol

The physical link is the existing AX309 1,000,000 baud 8N1 UART at a 50 MHz fabric clock. Framing retains version-1 magic/header/CRC and negotiates the stream protocol as dialect 2.

| Field | Bytes | Encoding |
|---|---:|---|
| Magic | 2 | A5 5A |
| Envelope version, kind | 2 | u8, u8 |
| Sequence/sample ID | 4 | u32 little-endian |
| Payload length | 2 | u16 little-endian |
| Payload | 0–2048 | Raw bytes |
| CRC | 2 | CRC-16/CCITT-FALSE, poly 0x1021, init 0xFFFF, little-endian; covers version through payload |

| Request | Length | Contents |
|---|---:|---|
| `30` HELLO | 0 | Envelope sequence is the session's random starting point |
| `31` FIRST | 1549 | u32 frame ID, u64 capture ns, u8 side (left 0, right 1), first 1,536 tensor bytes |
| `32` SECOND | 1536 | Remaining 1,536 bytes, same sequence as FIRST |

All metadata is little-endian. The first eye uses HELLO sequence + 1, then increments on each accepted SECOND modulo (2^{32}). The two halves are complete CRC-checked packets. Mini-batches of up to four frames are logical host units. The board commits each eye immediately after both fragments; no extra batch-control command or per-fragment ACK is needed. The host repays a credit only when it verifies the corresponding result. The negotiated maximum is two; the comparison harness can use one. Each CHW tensor is exactly 3,072 bytes. Valid eyes can arrive without their partner; host frame identity and side keep pairing explicit.

## Replies

| Kind | Length | Payload |
|---|---:|---|
| `B0` CAPS | 16 | u8 status=0, u8 protocol=2, u8 lanes, u8 credits=2, u32 model fingerprint=0x4DAA1000, u32 clock=50000000, u16 tensor size=3072, u16 reserved=0 |
| `B2` RESULT | 47 | Layout below, with envelope sequence equal to the sample ID |
| `BF` REJECT | 1 | status=1 for a parsed invalid command/order/length or occupied admission slot, when TX can reply |

| B2 byte offset | Value |
|---:|---|
| 0, 1 | u8 status=0, u8 class (0 OPEN, 1 CLOSED) |
| 2, 6, 14 | u32 frame ID, u64 capture ns, u8 side |
| 15, 19 | i32 native logits CLOSED, OPEN |
| 23, 27 | u32 total CNN clocks, u32 clocks committing MAC products |
| 31, 35 | u32 service clocks, u32 CNN non-MAC clocks |
| 39, 43 | u32 completed samples this session, u32 packet RX errors |

Service starts at controller dispatch of validated SECOND and ends when the completed CNN response is captured. It includes the second copy and controller handshakes. It excludes first/second wire time and TX scheduling. The result class and counters are validated along with every ID.

## Fault handling

- The CRC parser discards bad frames, packet lengths above 2,048 and incomplete frames after an interbyte idle timeout of 100 ms. A FIRST awaiting SECOND expires after 250 ms. Any detected framing/CRC error, invalid semantic length/order, invalid side or overflow poisons that session. An error with no trustworthy sequence may be silent.
- The FPGA admits packets only in the stated order. The receiver uses one mailbox; contested admission is rejected. During copy the next packet may fill its header but may only write payload after the fixed serial guard interval. A running result owns its metadata until sealed into the TX buffer. When a session is poisoned, a running computation can drain and its output is discarded.
- After an error the host discards the in-flight batch, labels failures unavailable and requires a fresh HELLO. Stop sending and allow at least 250 ms of idle after a mid-packet disconnect before reopening so any partial frame expires. There is no sample retry on an uncertain connection. An out-of-sequence, extra, late, duplicated, invalid or missing response cannot become a new sample.
- The application holds four prepared camera frames, dropping the oldest on overflow. Skipped IDs break temporal continuity. A frame older than the live age limit before or after inference becomes unavailable. Original capture timestamps are used for ocular analysis even if delivery is delayed. Offline replay has no wall-clock stale cutoff. CRC detects line errors and the fingerprint checks model compatibility.
