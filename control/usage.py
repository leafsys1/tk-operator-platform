"""Count upstream requests and the token usage returned by each provider."""
import json
import re
import threading

from . import store


def totals():
    return dict(calls=0, tokens_in=0, tokens_out=0, reported=0)


class Ledger:
    def __init__(self, path):
        self.path = path
        self.value = totals()
        self.lock = threading.Lock()
        store.atomic_json(path, self.value)

    def update(self, **changes):
        with self.lock:
            for key, value in changes.items():
                self.value[key] += value
            store.atomic_json(self.path, self.value)


class ResponseUsage:
    """Read JSON or SSE incrementally, keeping only one bounded payload."""
    def __init__(self, streaming):
        self.streaming = streaming
        self.pending = bytearray()
        self.skipping = False
        self.input = self.output = None

    def parse(self, raw):
        try:
            obj = json.loads(raw)
        except (ValueError, UnicodeError, RecursionError):
            return
        if not isinstance(obj, dict):
            return
        source = obj.get("message") if obj.get("type") == "message_start" else obj
        usage = source.get("usage") if isinstance(source, dict) else None
        if not isinstance(usage, dict):
            return
        def count(key):
            n = usage.get(key)
            return n if type(n) is int and n >= 0 else None
        value = count("prompt_tokens")
        if value is None and count("input_tokens") is not None:
            value = count("input_tokens") + (count("cache_read_input_tokens") or 0) + (count("cache_creation_input_tokens") or 0)
        if value is not None:
            self.input = value
        value = count("completion_tokens") if "completion_tokens" in usage else count("output_tokens")
        if value is not None:
            self.output = value

    def feed(self, data):
        chunks = data.split(b"\n") if self.streaming else [data]
        for i, chunk in enumerate(chunks):
            if len(self.pending) + len(chunk) > 8 * 1024 * 1024:
                self.skipping = True
                self.pending.clear()
            if not self.skipping:
                self.pending.extend(chunk)
            if i < len(chunks) - 1:
                self.line()
                self.skipping = False

    def line(self):
        if not self.skipping:
            if not self.streaming:
                self.parse(self.pending)
            elif self.pending.startswith(b"data:"):
                self.parse(self.pending[5:].strip())
        self.pending.clear()


def historical_steps(path):
    counts = totals()
    if path.is_file():
        with path.open("rb") as log:
            for line in log:
                if b'"step_end"' not in line:
                    continue
                try:
                    event = json.loads(line[15:] if line.startswith(b"@") else line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict) or event.get("type") != "status" or event.get("phase") != "step_end":
                    continue
                counts["calls"] += 1
                value = event.get("usage")
                if isinstance(value, dict) and all(type(value.get(k)) is int for k in ("inputTokens", "outputTokens")):
                    counts["tokens_in"] += value["inputTokens"]
                    counts["tokens_out"] += value["outputTokens"]
                    counts["reported"] += 1
    return counts


def summarize(rows, jobs, deliveries):
    groups = {tool: dict(totals(), historical_steps=0, missing_jobs=0) for tool in ("operator", "model")}
    for job in rows:
        folder = jobs / job["id"] / "output"
        ledger = folder / "usage.json"
        totals_for_tool = groups[job["tool"]]
        if ledger.is_file():
            values = json.loads(ledger.read_text())
        else:
            values = historical_steps(folder / "log")
            totals_for_tool["historical_steps"] += values["calls"]
            if values["calls"] == 0:
                totals_for_tool["missing_jobs"] += 1
        for key in totals():
            totals_for_tool[key] += values[key]
    archived = dict(totals(), reports=0, unmetered=0)
    for path in deliveries.glob("*/AGENT_REPORT.md"):
        with path.open("rb") as f:
            report = f.read(256 * 1024).decode("utf-8", errors="replace")
        match = re.search(r"^- 调用次数 (\d+)；prompt (\d+) tokens；completion (\d+) tokens；", report, re.M)
        if match:
            calls, inputs, outputs = map(int, match.groups())
            archived["calls"] += calls
            archived["reported"] += calls
            archived["tokens_in"] += inputs
            archived["tokens_out"] += outputs
            archived["reports"] += 1
        else:
            archived["unmetered"] += 1
    return dict(groups=groups, archive=archived)
