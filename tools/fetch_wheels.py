"""Download pip-resolved wheels in bounded HTTPS ranges and verify PyPI SHA256."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CURL = r'C:\Windows\System32\curl.exe'

def wheel(item, output):
    url = item['download_info']['url']
    name = url.rsplit('/', 1)[1]
    expected = item['download_info']['archive_info']['hashes']['sha256']
    destination = output / name
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
        print('Cached ' + name, flush=True)
        return
    size = item['download_info']['size']
    chunk_size = 1024 * 1024
    chunks = [(start, min(start + chunk_size, size) - 1) for start in range(0, size, chunk_size)]
    def fetch(bounds):
        start, end = bounds
        part = output / (name + f'.part-{start}')
        if not part.is_file() or part.stat().st_size != end - start + 1:
            subprocess.run([CURL, '--fail', '--location', '--silent', '--show-error', '--max-time', '180',
                            '--range', f'{start}-{end}', '--output', str(part), url], check=True)
        data = part.read_bytes()
        if len(data) != end - start + 1:
            raise ValueError('Incomplete range: ' + str(part))
        return data
    print(f'Downloading {name}: {size} bytes in {len(chunks)} ranges', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        data = b''.join(pool.map(fetch, chunks))
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Wheel SHA256 mismatch: ' + name)
    destination.write_bytes(data)
    print('Verified ' + name, flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--from-pip-log', type=Path)
    args = parser.parse_args()
    output = ROOT / 'RESULTS/tools/wheels'
    output.mkdir(parents=True, exist_ok=True)
    if args.from_pip_log:
        urls = list(dict.fromkeys(re.findall(r'https://files\.pythonhosted\.org/\S+\.whl(?=\.metadata)', args.from_pip_log.read_text())))
        def resolve(url):
            name, version = url.rsplit('/', 1)[1].split('-')[:2]
            with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json', timeout=45) as response:
                package = json.load(response)
            file = next(f for f in package['urls'] if f['filename'] == url.rsplit('/', 1)[1])
            return dict(metadata=dict(name=name, version=version), download_info=dict(url=url,
                        size=file['size'], archive_info=dict(hashes=dict(sha256=file['digests']['sha256']))))
        with ThreadPoolExecutor(max_workers=4) as pool:
            entries = list(pool.map(resolve, urls))
        if len(entries) < 4:
            raise ValueError('Incomplete pip resolution log')
        args.report.write_text(json.dumps(dict(install=entries), indent=2) + '\n')
    for item in json.loads(args.report.read_text())['install']:
        wheel(item, output)
