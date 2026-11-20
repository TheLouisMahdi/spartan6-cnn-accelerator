"""Package source, measured evidence and verified programming artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package(output, build, benchmark):
    record = json.loads((build / 'build.json').read_text())
    measured = json.loads((benchmark / 'report.json').read_text())
    if record.get('status') != 'PASS' or not record.get('timing_met') or measured.get('status') != 'PASS':
        raise ValueError('A passing physical benchmark and timing-checked build are required')
    if not measured.get('hardware') or measured['checks']['exact_hardware_mismatches']:
        raise ValueError('Missing exact physical hardware evidence')
    if (ROOT / '.git').exists():
        tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
        files = {ROOT / p for p in tracked if p and (ROOT / p).is_file()}
    else:
        files = {p for p in ROOT.iterdir() if p.is_file()}
        for name in ('PC', 'FPGA', 'RESEARCH', 'tools', 'RESULTS/models'):
            files.update(p for p in (ROOT / name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        files.update(p for p in (ROOT / 'RESULTS').iterdir() if p.is_file() and p.suffix != '.log')
    files.update(ROOT.glob('RESULTS/delivery/**/*'))
    files = {p for p in files if p.is_file() and p.name != 'wheel-range-probe' and 'preliminary-comparison' not in p.parts}
    for name, expected in record['sha256'].items():
        path = build / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Build artifact changed: ' + name)
        files.add(path)
    files.add(build / 'build.json')
    for pattern in ('*.syr', '*.mrp', '*.twr', '*.par', '*.log'):
        files.update(build.glob(pattern))
    files.update(p for p in benchmark.rglob('*') if p.is_file())
    for pattern in ('*.log', '*.json', '*.csv', 'wire_outputs.hex'):
        files.update((ROOT / 'RESULTS/runs').rglob(pattern))
    files.update(ROOT.glob('RESULTS/tools/wheels/*.whl'))
    files.update(p for p in (ROOT / 'RESULTS/tools/iverilog/ucrt64').rglob('*') if p.is_file())
    files.add(ROOT / 'RESULTS/tools/iverilog/provenance.json')
    files.add(ROOT / 'RESULTS/models/face_landmarker.task')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            relative = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            manifest.append(hashlib.sha256(data).hexdigest() + '  ' + relative)
            archive.writestr('SPARTAN6_CNN_ACCELERATOR_FINAL/' + relative, data)
        archive.writestr('SPARTAN6_CNN_ACCELERATOR_FINAL/RELEASE_MANIFEST.sha256', '\n'.join(manifest) + '\n')
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('Release ZIP integrity failed')
        for line in archive.read('SPARTAN6_CNN_ACCELERATOR_FINAL/RELEASE_MANIFEST.sha256').decode().splitlines():
            sha, name = line.split('  ', 1)
            if hashlib.sha256(archive.read('SPARTAN6_CNN_ACCELERATOR_FINAL/' + name)).hexdigest() != sha:
                raise ValueError('Release manifest mismatch: ' + name)
    sha = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.zip.sha256').write_text(sha + '  ' + output.name + '\n')
    print(json.dumps(dict(path=str(output), files=len(manifest), bytes=output.stat().st_size, sha256=sha)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    args = parser.parse_args()
    package(args.output.resolve(), args.build.resolve(), args.benchmark.resolve())
