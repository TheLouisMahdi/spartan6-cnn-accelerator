"""Deterministically generate arithmetic ROM goldens and unlabeled ROI replay assets."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "RESULTS/fixtures"
ROM = ROOT / "FPGA/generated"
# Collected from: bundled Intel OMZ conversion and deployment.json.
LAYERS = ((10, 3, 3, 14), (20, 10, 3, 14), (50, 20, 3, 15), (2, 50, 1, 15))


def words(path, width):
    values = [int(s, 16) for s in path.read_text().split()]
    return [v - (1 << width) if v >= (1 << (width - 1)) else v for v in values]


def reference(image, weights, biases):
    """Straightforward convolution/pooling with Python integer arithmetic."""
    size = 32
    source = [(int(v-127)*65536+127)//255 for v in map(int, image)]
    wi = bi = 0
    for i, (outputs, channels, k, shift) in enumerate(LAYERS):
        conv_size = size - k + 1
        terms = channels*k*k
        offsets = [ic*size*size+ky*size+kx for ic in range(channels)
                   for ky in range(k) for kx in range(k)]
        full = []
        for oc in range(outputs):
            taps = list(zip(offsets, weights[wi:wi+terms]))
            bias = biases[bi+oc]
            wi += terms
            channel = []
            for y in range(conv_size):
                for x in range(conv_size):
                    base = y*size+x
                    acc = bias+sum(source[base+offset]*value for offset,value in taps)
                    channel.append((acc + (1 << (shift-1))) >> shift)
            if i < 2:
                full.extend(max(0, channel[j], channel[j+1], channel[j+conv_size], channel[j+conv_size+1])
                            for y in range(conv_size//2) for x in range(conv_size//2)
                            for j in (2*y*conv_size+2*x,))
            elif i == 3:
                full.append(max(channel))
            else:
                full.extend(channel)
        bi += outputs
        size = conv_size//2 if i < 2 else conv_size
        source = full
        yield full


def hex_file(path, values, digits):
    bits = digits*4
    path.write_bytes("".join(f"{v & ((1 << bits)-1):0{digits}x}\n" for v in values).encode("ascii"))


def replay_bytes(images):
    arrays = {"frame_id": np.arange(7, dtype="<u4")+0xFFFF1000,
              "capture_ns": np.arange(7, dtype="<u8")*67_000_000+0x0102030405060708,
              "pixels": images[np.array([[0,1],[2,3],[3,2],[1,0],[0,2],[1,3],[0,0]])],
              "valid": np.array([[1,1],[1,1],[1,0],[0,1],[0,0],[1,1],[1,1]], dtype=bool)}
    archive = io.BytesIO()
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name, values in arrays.items():
            data = io.BytesIO()
            np.save(data, values, allow_pickle=False)
            entry = zipfile.ZipInfo(name + ".npy", (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            z.writestr(entry, data.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
    return archive.getvalue()


def prepare(destination=DEST):
    destination.mkdir(parents=True, exist_ok=True)
    y, x = np.indices((32, 32))
    r = np.random.default_rng(611)
    images = np.asarray([np.zeros((3,32,32)), np.full((3,32,32),255),
                         [x*8, y*8, ((x+y)%2)*255], r.integers(0,256,(3,32,32))], dtype=np.uint8)
    weights, biases = words(ROM/"omz_weights.hex",16), words(ROM/"omz_biases.hex",48)
    hex_file(destination/"inputs.hex", map(int, images.ravel()), 2)
    outputs = [v for image in images for layer in reference(image.ravel(), weights, biases) for v in layer]
    hex_file(destination/"expected.hex", outputs, 8)
    (destination/"replay.npz").write_bytes(replay_bytes(images))
    meta = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(destination.iterdir())
            if p.suffix in (".hex", ".npz")}
    (destination/"hashes.json").write_bytes((json.dumps(meta, indent=2)+"\n").encode("ascii"))


if __name__ == "__main__":
    prepare()
