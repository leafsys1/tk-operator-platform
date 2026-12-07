import time

import pytest

from control import job_failure, worker
from control.job_events import format_entries
from control.remote import Remote


def test_cleanup_preserves_original_outcome():
    failed = {"status":"cleanup-required","execution_status":"failed","message":"cleaning",
              "failure":"NPU busy","failure_phase":"prepare","agent_report":"another container mapped the device"}
    clean = {"status":"failed","message":"已补做远端清理"}
    result = job_failure.after_cleanup(failed,clean)
    assert result["status"] == "failed" and result["failure_phase"] == "prepare"
    assert result["message"] == "NPU busy · 远端清理完成"
    assert result["agent_report"] == failed["agent_report"]
    assert job_failure.after_cleanup(failed,{"status":"cleanup-required"})["status"] == "cleanup-required"


def test_device_occupancy_uses_physical_card_indexes(monkeypatch):
    remote = Remote({"cards":[1,4]}, "fixture", 0, 1, "/fixture")
    output = """| NPU     Chip              | Process id    | Process name |
| 0       0                 | 123           | test         |
| 4       0                 | 345           | test         |
"""
    monkeypatch.setattr(remote,"command",lambda *args,**kwargs:(0,output))
    assert remote.ascend_busy_cards() == [4]


@pytest.mark.parametrize("resource_error", [False,True])
def test_bounded_recovery_keeps_workspace_and_records_failure(tmp_path, monkeypatch, resource_error):
    monkeypatch.setattr(worker,"OUTPUT",tmp_path)
    log = worker.Log()
    config = {"tool":"model","nodes":[],"remote_root":"/fixture","deadline":time.time()+300}
    job = worker.Job(config,log)
    attempts = []
    def fake_run(config,port,log,recovery):
        attempts.append(recovery)
        if resource_error:
            log.agent_error = job_failure.diagnostic("ENOSPC")
            return 1
        return 0
    monkeypatch.setattr(worker,"run_agent",fake_run)
    monkeypatch.setattr(job,"verify_agent",lambda _: ("succeeded","复验通过") if len(attempts)>1
                        else ("incomplete","缺少 reproduce.sh"))
    status, _ = job.finish_agent(0,[])
    if resource_error:
        assert len(attempts) == 1 and status == "failed"
    else:
        assert attempts == ["","缺少 reproduce.sh"] and status == "succeeded"
    assert any(e["label"] == "失败原因" for e in format_entries((tmp_path/"log").read_text())["entries"])
