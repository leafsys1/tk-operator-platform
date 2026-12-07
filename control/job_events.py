"""Presentation of both timestamped worker logs and older dsh transcripts."""
import json
import re
from collections import deque

PHASES = {
    "connect": "连接算力", "prepare": "准备运行环境", "replay": "复现历史方案",
    "profile": "画像", "probe": "探路", "triage": "分类与修复", "validate": "验证", "delivery": "制作交付物",
    "agent": "Agent 执行", "verify": "独立复验", "archive": "归档交付物", "cleanup": "清理资源",
}
STAMP = re.compile(r"^@(\d{13}) (.*)$")
NODE = re.compile(r"^(\[节点 \d+ [^\]]+\]) ?(.*)$")


def transcript(line):
    stamp = STAMP.match(line)
    return (int(stamp[1]), stamp[2]) if stamp else (None, line)


def format_entries(text):
    entries = deque(maxlen=1000)
    stage = started = None
    calls = {}
    offset = 0
    for raw in text.split("\n"):
        entry_id = offset
        offset += len(raw) + 1
        stamp, line = transcript(raw.rstrip("\r"))
        if not line.strip():
            continue
        event = {}
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except ValueError:
                # The worker may be writing or have reached the raw log cap.
                continue
            if not isinstance(event, dict):
                continue
        kind = event.get("type")
        phase = event.get("phase")
        label = "执行输出"
        summary, detail = line, ""
        node = NODE.match(line)
        if kind == "toolchain_stage" and isinstance(phase, str) and phase in PHASES:
            stage, label, summary = phase, PHASES[phase], str(event.get("message") or PHASES[phase])
            started = started or stamp
        elif kind in ("toolchain_failure", "toolchain_agent_report", "error"):
            label = {"toolchain_failure":"失败原因", "toolchain_agent_report":"Agent 回报", "error":"Agent 异常"}[kind]
            summary = str(event.get("message") or label)
        elif kind == "status":
            if phase == "step_start":
                label, summary = "Agent 步骤", f"第 {event.get('turn', '—')} 轮 · 步骤 {event.get('step', '—')}"
            elif phase == "turn_end":
                label, summary = "Agent 轮次", f"第 {event.get('turn', '—')} 轮已结束"
            else:
                continue
        elif kind == "tool_call":
            tool = str(event.get("tool") or "工具")[:80]
            calls[str(event.get("callId"))] = tool
            label, summary = "Agent 调用", f"调用 {tool}"
        elif kind == "tool_result":
            tool = calls.get(str(event.get("callId")), "工具")
            result = {"success": "成功", "ok": "成功", "error": "失败", "failed": "失败"}.get(str(event.get("status")), "已返回")
            label, summary = "调用结果", f"{tool} · {result}"
        elif kind in ("final", "text"):
            detail = str(event.get("text") or "").strip()
            if not detail or (kind == "text" and len(detail) < 3):
                continue
            label = "Agent 总结" if kind == "final" else "Agent 输出"
            summary = "查看 Agent 总结" if kind == "final" else detail.splitlines()[0]
        elif kind or re.match(r"^(?:\[DEBUG\]|DEBUG\b)", line):
            continue
        elif node:
            label, summary = node[1], node[2]
            if "SSH 已连接" in summary and stage in (None, "connect"):
                stage = "connect"
            if "已分配卡" in summary and stage in (None, "connect", "prepare"):
                stage = "prepare"
        elif line.startswith("[dsh]"):
            stage, label, summary = "agent", "Agent 介入", line.removeprefix("[dsh]").strip()
        elif ("转入 Agent" in line or "启动 Agent 工作流" in line or "Agent 继续验证" in line):
            stage, label = "agent", "Agent 介入"
        elif line.startswith("执行异常"):
            label = "执行异常"
        if len(summary) > 220:
            detail = detail or summary
            summary = summary[:220] + "…"
        entry = {"id": entry_id, "time": stamp, "label": label, "text": summary}
        if detail and detail != summary:
            entry["detail"] = detail[:16000]
        entries.append(entry)
    return {"entries": list(entries), "stage": PHASES.get(stage), "started_at": started,
            "older_omitted": bool(entries and entries[0]["id"] > 0 and len(entries) == entries.maxlen)}


def format_log(path):
    try:
        with path.open("rb") as file:
            raw = file.read(2 * 1024 * 1024 + 64 * 1024)
    except FileNotFoundError:
        raw = b""
    return format_entries(raw.decode("utf-8", errors="replace"))
