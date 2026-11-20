"""Install the documented Icarus 13 MSYS2 package into RESULTS/tools only."""
import hashlib
import html
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'RESULTS/tools/iverilog'
PREFIX = 'mingw-w64-ucrt-x86_64-'
seen = set()
records = []

def fetch(url, destination):
    subprocess.run([r'C:\Windows\System32\curl.exe', '--fail', '--location',
                    '--silent', '--show-error', '--max-time', '300',
                    '--output', str(destination), url], check=True)
    return destination.read_bytes()

def install(name):
    if name in seen:
        return
    seen.add(name)
    page_url = 'https://packages.msys2.org/packages/' + name
    page = fetch(page_url, DEST / (name + '.html')).decode()
    url = html.unescape(re.search(r'href="(https://mirror\.msys2\.org/mingw/ucrt64/[^" ]+\.pkg\.tar\.zst)"', page)[1]).replace('https://mirror.msys2.org/', 'https://repo.msys2.org/')
    if name == PREFIX + 'iverilog' and 'iverilog-1~13.0-' not in url:
        raise RuntimeError('Expected project-pinned Icarus 13.0')
    section = page.split('SHA256:', 1)[1].split('Last Packager:', 1)[0]
    sha = re.search(r'\b[a-f0-9]{64}\b', section)[0]
    package = DEST / url.rsplit('/', 1)[1]
    if not package.is_file() or hashlib.sha256(package.read_bytes()).hexdigest() != sha:
        data = fetch(url, package.with_suffix('.download'))
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError('Package SHA256 mismatch: ' + name)
        package.write_bytes(data)
    listing = subprocess.check_output([r'C:\Windows\System32\tar.exe', '-tf', str(package)], text=True)
    if any(p.startswith(('/', '\\')) or '..' in p.replace('\\', '/').split('/') for p in listing.splitlines()):
        raise ValueError('Unsafe archive member')
    subprocess.run([r'C:\Windows\System32\tar.exe', '-xf', str(package), '-C', str(DEST)], check=True)
    records.append(dict(name=name, url=url, sha256=sha, metadata_url=page_url))
    print('Installed ' + name, flush=True)
    dependencies = page.split('Dependencies:', 1)[1].split('Optional Dependencies:', 1)[0]
    for dep in sorted(set(re.findall(r'/packages/(' + PREFIX + r'[^"/#?]+)', dependencies))):
        install(dep)

if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    install(PREFIX + 'iverilog')
    (DEST / 'provenance.json').write_text(json.dumps(records, indent=2) + '\n')
