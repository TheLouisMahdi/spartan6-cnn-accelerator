"""An exported product must work without Git installed or a .git directory."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'PC'))
from source_provenance import git_provenance


class SourceProvenanceTests(unittest.TestCase):
    def test_export_without_git_metadata_records_unknown(self):
        with patch('source_provenance.subprocess.run', side_effect=subprocess.CalledProcessError(128, 'git')):
            self.assertEqual(git_provenance(Path('.')), dict(revision=None, dirty=None, status=None))

    def test_machine_without_git_records_unknown(self):
        with patch('source_provenance.subprocess.run', side_effect=FileNotFoundError('git')):
            self.assertIsNone(git_provenance(Path('.'))['revision'])
