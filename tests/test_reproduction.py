import base64
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from control import reproduction


class ContainerShell:
    def __init__(self, directory):
        self.directory = directory

    def run(self, command, timeout, cancel):
        result = subprocess.run(["bash", "-c", command], cwd=self.directory, timeout=timeout,
                                capture_output=True, text=True)
        return result.returncode, result.stdout + result.stderr


def test_package_replays_from_files_in_a_clean_directory(tmp_path):
    import zipfile
    source = tmp_path / "delivery"
    source.mkdir()
    (source/"reproduce.sh").write_text("set -eu\ngrep -Fx reference fixture.txt\n")
    (source/"fixture.txt").write_text("reference\n")
    recipe = {"files": reproduction.collect(source), "subject": "fixture/model"}
    remote = tmp_path / "clean"
    remote.mkdir()
    assert "reference" in reproduction.replay(ContainerShell(remote), recipe, time.time()+15, threading.Event())
    reproduction.save(tmp_path, recipe)
    with zipfile.ZipFile(tmp_path/"reproduction.zip") as archive:
        assert archive.read("reproduce.sh") == (source/"reproduce.sh").read_bytes()
    recipe["files"]["fixture.txt"] = base64.b64encode(b"wrong").decode()
    with pytest.raises(ValueError):
        reproduction.replay(ContainerShell(remote), recipe, time.time()+15, threading.Event())


def test_historical_lookup_uses_manifest_subject(tmp_path):
    package = tmp_path/"export"
    package.mkdir()
    (package/"weights_manifest.json").write_text(json.dumps({"model":"owner/old"}))
    (package/"entry.py").write_text("print('example')")
    assert reproduction.historical("owner/new",tmp_path) is None
    assert "entry.py" in reproduction.historical("owner/old",tmp_path)["files"]
