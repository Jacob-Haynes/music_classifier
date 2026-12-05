import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, 'tests', 'fixtures')
sys.path.insert(0, ROOT)


@pytest.fixture
def track(tmp_path):
    """Copies a fixture (tone.mp3 / tone.aif / tone.wav) into tmp_path and returns its path."""
    def copy(name, dest_dir=None, new_name=None):
        dest_dir = dest_dir or tmp_path
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, new_name or name)
        shutil.copy(os.path.join(FIXTURES, name), dest)
        return str(dest)
    return copy
