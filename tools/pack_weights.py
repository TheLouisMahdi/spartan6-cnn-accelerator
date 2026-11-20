"""Repack the shipped fixed-point coefficients. No model execution or training."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "FPGA/generated"
LAYERS = ((10, 27), (20, 90), (50, 180), (2, 50))


def write_words(path, words):
    path.write_bytes(("".join(word + "\n" for word in words)).encode("ascii"))


def pack():
    weights = (SOURCE / "omz_weights.hex").read_text().split()
    biases = (SOURCE / "omz_biases.hex").read_text().split()
    assert len(weights) == 11170 and len(biases) == 128
    for lanes in (4, 8):
        weight_words, bias_words = [], []
        weight_base = bias_base = 0
        for channels, length in LAYERS:
            for group in range(0, channels, lanes):
                bias_words.append("".join(biases[bias_base + c] if c < channels else "0" * 12
                                          for c in reversed(range(group, group + lanes))))
                for k in range(length):
                    weight_words.append("".join(weights[weight_base + c * length + k] if c < channels else "0000"
                                                for c in reversed(range(group, group + lanes))))
            weight_base += channels * length
            bias_base += channels
        for page, begin in enumerate(range(0, len(weight_words), 1024)):
            chunk = weight_words[begin:begin + 1024]
            write_words(SOURCE / f"stream_p{lanes}_w{page}.hex",
                        chunk + ["0" * (4 * lanes)] * (1024 - len(chunk)))
        write_words(SOURCE / f"stream_p{lanes}_b.hex",
                    bias_words + ["0" * (12 * lanes)] * (32 - len(bias_words)))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCE.glob("stream_*.hex"))}
    (SOURCE / "stream_assets.json").write_bytes((json.dumps(hashes, indent=2) + "\n").encode("ascii"))


if __name__ == "__main__":
    pack()
