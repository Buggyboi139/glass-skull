"""Tests write chats, runs, pins and settings: never into the real data/ folder."""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile

# glass_skull.config reads this once, so it is set before any test imports the app
_DATA_DIR = tempfile.mkdtemp(prefix="glass-skull-tests-")
os.environ["GLASS_SKULL_DATA_DIR"] = _DATA_DIR
atexit.register(shutil.rmtree, _DATA_DIR, ignore_errors=True)
