"""Record Git provenance when available; exported ZIPs retain file hashes."""
import subprocess


def git_provenance(root):
    try:
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True,
                                  text=True, check=True, timeout=10).stdout.strip()
        status = subprocess.run(['git', 'status', '--porcelain'], cwd=root, capture_output=True,
                                text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return dict(revision=None, dirty=None, status=None)
    return dict(revision=revision, dirty=bool(status), status=status)
