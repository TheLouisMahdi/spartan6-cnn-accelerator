"""Install a checked, project-local Icarus Verilog 13 runtime on Windows x64."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

DEFAULT = Path(__file__).resolve().parents[1] / "RESULTS/tools/iverilog"
REPOSITORY = "https://repo.msys2.org/mingw/ucrt64/"
# Filenames and SHA256 values are published at https://packages.msys2.org/
# Include MinGW's C++ and threading DLLs so a clean Windows PATH works.
PACKAGES = {
    "iverilog-1~13.0-2": "fd4d7d7cb60cda1eb437f5476673503d92964cf47ce6c11b460eb3bd05c43582",
    "bzip2-1.0.8-4": "f03a2174034ddd2d96cecd34f617c5f8e2ef86c812b8d2bb3b8875257f2c8bfa",
    "readline-8.3.003-1": "de2423c2e10fcd88272a0ab2f833f6a082cfe613d4c17c2f548cc50a5d2190c4",
    "termcap-1.3.1-8": "c7891143e252568d8d46df72b3aefea932f4166771e17f22317218d7dd2af23c",
    "zlib-1.4-2": "172541cf5e2391a402f092104988699b0163129d22be1d6b4b201bfb84af6fcf",
    "libgcc-16.2.0-7": "bc0ae31c582e0847964b4c8c4b55bb2404a9b7ddce7ebf0b176b6693b76e0c62",
    "libstdc++-16.2.0-7": "4dd4b216b0e92ffa160127dd50620372609e98cb219ff1c5dcb9b3fbfe153253",
    "libwinpthread-14.0.0.r598.ge3d18511f-1": "c35d6be83d141c8cfbb61f1637dd4b53aac8f5562d766aa26d0741c40bad4e4d",
}


def unpack(tar, work, package, digest):
    filename = "mingw-w64-ucrt-x86_64-" + package + "-any.pkg.tar.zst"
    with urlopen(REPOSITORY + filename, timeout=45) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {filename}")
    archive = work / filename
    archive.write_bytes(data)
    members = subprocess.check_output([tar, "-tf", archive], text=True, errors="replace").splitlines()
    keep = []
    for member in members:
        path = PurePosixPath(member)
        if member.endswith("/") or ".." in path.parts:
            continue
        if ((path.parent == PurePosixPath("ucrt64/bin") and
             (path.suffix == ".dll" or path.name in ("iverilog.exe", "vvp.exe")))
                or path.is_relative_to("ucrt64/lib/ivl") or path.is_relative_to("ucrt64/share/licenses")):
            keep.append(member)
    if not keep:
        raise ValueError(f"No runtime files in {filename}")
    subprocess.run([tar, "-xf", archive, "-C", work, *keep], check=True)


def verify(prefix, work):
    binary = prefix / "ucrt64/bin"
    env = dict(os.environ, PATH=str(binary) + os.pathsep + str(Path(os.environ["SystemRoot"]) / "System32"))
    source = work / "probe.v"
    source.write_text('module probe; initial $display("icarus-ready"); endmodule\n', encoding="ascii")
    image = work / "probe.vvp"
    subprocess.run([binary / "iverilog.exe", "-g2001", "-o", image, source],
                   cwd=work, env=env, check=True, timeout=30)
    output = subprocess.check_output([binary / "vvp.exe", image], cwd=work, env=env, text=True, timeout=30)
    if output.strip() != "icarus-ready":
        raise ValueError("Icarus failed the compile-and-run check")


def cache_matches(target, record):
    try:
        saved = json.loads(record.read_text())
        files = saved["files"]
        if saved["packages"] != PACKAGES or not {"bin/iverilog.exe", "bin/vvp.exe"}.issubset(files):
            return False
        for name, digest in files.items():
            path = (target / name).resolve()
            if not path.is_relative_to(target) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def install(destination):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "ucrt64"
    marker = destination / "provenance.json"
    with TemporaryDirectory(dir=destination) as temporary:
        work = Path(temporary)
        if cache_matches(target, marker):
            verify(destination, work)
            print(target / "bin/iverilog.exe")
            return
        tar = shutil.which("tar.exe")
        if not tar:
            raise FileNotFoundError("Windows tar.exe with zstd support is required")
        for package, digest in PACKAGES.items():
            unpack(tar, work, package, digest)
        verify(work, work)
        payload = work / "ucrt64"
        files = {p.relative_to(payload).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in payload.rglob("*") if p.is_file()}
        if not target.exists():
            try:
                payload.rename(target)
            except FileExistsError:
                pass  # A concurrent install published the same package set.
        if payload.exists():
            for name, digest in files.items():
                final = target / name
                if final.is_file() and hashlib.sha256(final.read_bytes()).hexdigest() == digest:
                    continue
                final.parent.mkdir(parents=True, exist_ok=True)
                (payload / name).replace(final)
        verify(destination, work)
        staged_marker = work / "provenance.json"
        staged_marker.write_text(json.dumps({"packages": PACKAGES, "files": files}, indent=2) + "\n")
        staged_marker.replace(marker)
    print(target / "bin/iverilog.exe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This runtime requires Windows x64")
    try:
        install(args.output)
    except (OSError, URLError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Icarus installation failed: {exc}\n")
