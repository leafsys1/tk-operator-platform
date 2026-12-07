"""Compact failure descriptions and separate cleanup outcomes."""
import re

BUSY = re.compile(r"Resource_Busy\(EL0020\)|occupied by multiple containers", re.I)


def concise(value):
    # The detailed output stays in the execution log. Avoid retaining credential-shaped strings in task summaries.
    text = " ".join(str(value).split())
    text = re.sub(r"(?i)(Bearer\s+)[\w.-]+|(?:sk-|ghp_)[\w-]{8,}", "[已遮蔽]", text)
    return text[:360]


def diagnostic(value):
    text = str(value)
    if "ENOSPC" in text or "No space left on device" in text:
        return "工作区写入失败（ENOSPC，空间或 inode 不足）"
    if BUSY.search(text):
        return "昇腾设备被多个容器占用（Resource_Busy EL0020）"
    if "Timeout opening channel" in text:
        return "SSH 打开通道超时"
    return concise(text)


def legacy_reason(log, message):
    if message not in ("已补做远端清理", "远端清理未确认，卡保持预留", "执行失败"):
        return None
    if "ENOSPC" in log:
        return diagnostic("ENOSPC")
    if BUSY.search(log):
        return diagnostic("Resource_Busy(EL0020)")
    matches = re.findall(r"执行异常 \([^)]*\): ([^\r\n]+)", log)
    return diagnostic(matches[-1]) if matches else None


def after_cleanup(original, result):
    if original is None:
        return result
    status = original.get("execution_status") or original.get("status")
    if status == "cleanup-required":
        status = "failed"
    cleaned = result["status"] != "cleanup-required"
    reason = original.get("failure") or original["message"]
    cleanup = "远端清理完成" if cleaned else "远端清理未确认，卡保持预留"
    return result | {"status":status if cleaned else "cleanup-required", "execution_status":status,
                     "message":reason + " · " + cleanup, "failure":original.get("failure"),
                     "failure_phase":original.get("failure_phase"),"cleanup":cleanup,
                     "agent_report":original.get("agent_report")}
