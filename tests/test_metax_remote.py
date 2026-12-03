import pytest

from control.remote import Remote, RemoteError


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
