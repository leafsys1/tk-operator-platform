import base64
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from control import environments, reproduction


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
    saved_image = "sha256:" + "a"*64
    (package/"run.sh").write_text('IMAGE="${IMAGE:-' + saved_image + '}"\n')
    assert reproduction.historical("owner/new",tmp_path) is None
    recipe = reproduction.historical("owner/old",tmp_path)
    assert "entry.py" in recipe["files"]
    assert recipe["image"] == saved_image


def test_collect_and_replay_nested_operator_package(tmp_path):
    source = tmp_path / "source"
    (source / "ops" / "kernels").mkdir(parents=True)
    (source / "ops" / "kernels" / "add.txt").write_text("npu fixture\n")
    (source / "ops" / "empty.txt").touch()
    (source / "reproduce.sh").write_text("set -eu\ntest -f ops/empty.txt\ngrep -Fx 'npu fixture' ops/kernels/add.txt\n")
    files = reproduction.collect(source)
    assert set(files) == {"reproduce.sh", "ops/empty.txt", "ops/kernels/add.txt"}
    assert "npu fixture" in reproduction.replay(ContainerShell(tmp_path), {"files": files},
                                                time.time() + 15, threading.Event())
    (source / "ops" / "link.txt").symlink_to(tmp_path / "unrelated")
    with pytest.raises(ValueError, match="只接受普通文件和目录"):
        reproduction.collect(source)


def test_environment_matching_ignores_card_ordinal_and_image_alias():
    original = [{"cards": [0], "image": "same-image", "tag": "image:original", "source": "/same"}]
    assert reproduction.matches_environments(original, [original[0] | {"cards":[3], "tag":"other-alias"}])
    assert not reproduction.matches_environments(original, [original[0] | {"cards":[0,3]}])
    assert not reproduction.matches_environments(original, [original[0] | {"image":"other-image"}])


def test_historical_image_beats_generic_local_image_without_pull():
    saved_image = "sha256:" + "a"*64

    class Host:
        node = {"runtime": {}, "accelerator": "ascend"}

        def command(self, argv, timeout):
            if argv == ["uname", "-m"]:
                return 0, "aarch64"
            if argv == ["npu-smi", "info", "-l"]:
                return 0, "NPU Name: fixture"
            if argv[:3] == ["docker", "image", "ls"]:
                return 0, "vllm-ascend:latest"
            if argv[:3] == ["docker", "image", "inspect"]:
                assert argv[-1] == saved_image
                return 0, f"linux arm64 {saved_image}"
            assert argv[:2] == ["docker", "run"]
            assert saved_image.removeprefix("sha256:") in argv
            return 0, ""

    assert environments.resolve(Host(), "model load", "model", {}, preferred_image=saved_image)["image"] == saved_image


def test_missing_local_images_use_digest_pinned_catalog():
    missing = "sha256:" + "a"*64
    approved = "registry.example/approved/model@sha256:" + "b"*64
    image_id = "sha256:" + "c"*64

    class Host:
        node = {"runtime": {}, "accelerator": "ascend"}
        pulled = False

        def command(self, argv, timeout):
            if argv == ["uname", "-m"]:
                return 0, "aarch64"
            if argv == ["npu-smi", "info", "-l"]:
                return 0, "NPU Name: fixture"
            if argv[:3] == ["docker", "image", "ls"]:
                return 0, ""
            if argv[:3] == ["docker", "image", "inspect"]:
                assert argv[-1] in (missing, approved)
                if argv[-1] == approved and self.pulled:
                    return 0, f"linux arm64 {image_id}"
                return 1, "No such image"
            if argv[:2] == ["docker", "pull"]:
                assert argv == ["docker", "pull", approved]
                self.pulled = True
                return 0, ""
            assert argv[:2] == ["docker", "run"]
            assert image_id.removeprefix("sha256:") in argv
            return 0, ""

    chosen = environments.resolve(Host(), "model load", "model", {"ascend/arm64/model": [approved]}, missing)
    assert chosen["image"] == image_id
