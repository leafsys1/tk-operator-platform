import pytest

from control.remote import Remote, RemoteError


def test_container_start_uses_full_local_image_id_on_legacy_docker(monkeypatch):
    image_id = "a" * 64
    node = {"cards": [2], "runtime": {"image": "sha256:" + image_id, "network": "bridge", "source": ""}}
    remote = Remote(node, "test", 0, 1, "/data/toolchain/test")
    calls = []

    def command(args, timeout):
        calls.append(args)
        if args[:3] == ["stat", "-c", "%g"]:
            assert args[3:] == ["/dev/davinci2", "/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"]
            return 0, "1001\n1001\n1001\n1001\n"
        if args[:2] == ["bash", "-c"]:
            script = args[2]
            if "--pull" in script:
                return 125, "unknown flag: --pull"
            assert f' "${{mounts[@]}}" {image_id} -c ' in script
            assert "--device /dev/davinci2" in script
            assert "ASCEND_RT_VISIBLE_DEVICES=0" in script and "TOOLCHAIN_ASCEND_HOST_DEVICES=2" in script
            assert script.count("--group-add 1001") == 1
            assert "--cap-drop ALL" in script and "--privileged" not in script
            return 0, "fixture-container-id"
        assert args == ["docker", "logs", remote.name]
        return 0, "TK_NPU_LEASE_READY"

    monkeypatch.setattr(remote, "command", command)
    remote.prepare(60)
    assert len(calls) == 3

    node["runtime"]["image"] = "mutable:latest"
    with pytest.raises(RemoteError, match="已校验的本地镜像 ID"):
        remote.prepare(60)
    assert len(calls) == 3


def test_metax_exposes_only_selected_pci_nodes(monkeypatch):
    remote = Remote({"accelerator": "metax"}, "test", 0, 1, "/data/toolchain/test")
    records = {
        ("mx-smi", "-L"): (0, "GPU#0 MXC600-U 0000:5c:00.0 Available (UUID: GPU-ab12)\n"
                            "GPU#1 MXC600-U 0000:5d:00.0 Available (UUID: GPU-cd34)"),
        ("mx-smi", "--show-process", "-i", "1"): (0, "| no process found |"),
        ("readlink", "-e", "/dev/dri/by-path/pci-0000:5d:00.0-card",
         "/dev/dri/by-path/pci-0000:5d:00.0-render"): (0, "/dev/dri/card2\n/dev/dri/renderD129\n"),
    }
    monkeypatch.setattr(remote, "command", lambda args, timeout: records[tuple(args)])
    args = remote.metax_devices([1])
    assert args == ["--device", "/dev/mxcd", "--group-add", "video", "--device", "/dev/dri/card2",
                    "--device", "/dev/dri/renderD129", "--env", "TOOLCHAIN_METAX_HOST_DEVICES=1"]
    records[("mx-smi", "--show-process", "-i", "1")] = (0, "| 1 123 job 1000 |")
    with pytest.raises(RemoteError, match="在用"):
        remote.metax_devices([1])
    with pytest.raises(RemoteError, match="不可用"):
        remote.metax_devices([2])
