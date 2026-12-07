"""Worker milestones and time estimates for model adaptations."""
import hashlib
import json
import statistics

from . import job_events, store

AGENT_PHASES = {
    "profile": "画像",
    "probe": "探路",
    "triage": "分类与修复",
    "validate": "验证",
    "delivery": "制作交付物",
}
PREPARATION = ("connect", "prepare")
POSTPROCESS = ("verify", "archive", "cleanup")
PHASE_LABELS = job_events.PHASES | AGENT_PHASES
MIN_SAMPLES = 3


def environment_key(config, environments):
    nodes = [dict(environment={key: env.get(key) for key in ("image", "driver", "architecture", "accelerator")},
                  cards=len(node["cards"]), identity=node.get("machine_id") or node.get("name"))
             for node, env in zip(config["nodes"], environments, strict=True)]
    return hashlib.sha256(store.encode([config.get("subject"), config["task"], nodes]).encode()).hexdigest()


def snapshot(folder):
    try:
        return json.loads((folder / "progress.json").read_text())
    except (FileNotFoundError, ValueError):
        return None


def plan(route, events):
    if route == "replay":
        return (*PREPARATION, "replay", "archive", "cleanup")
    if route == "agent":
        fallback = ("replay",) if "replay" in events else ()
        return (*PREPARATION, *fallback, *AGENT_PHASES, *POSTPROCESS)
    return (*PREPARATION, "replay", *AGENT_PHASES, *POSTPROCESS)


def eta(data, peers, now):
    if not data["key"] or not data["route"] or not data["events"]:
        return None
    phase, _, start = data["events"][-1]
    samples = []
    for peer in peers:
        if peer["key"] != data["key"] or peer["route"] != data["route"] or not peer.get("finished"):
            continue
        # Compare the most recent entry to a stage, including real retry paths.
        previous = [t for p, _, t in peer["events"] if p == phase]
        if previous and peer["finished"] > previous[-1]:
            samples.append(peer["finished"] - previous[-1])
    if len(samples) < MIN_SAMPLES:
        return None
    remaining = round(statistics.median(samples) - max(0, now - start))
    return {"seconds": remaining if remaining > 0 else None, "samples": len(samples)}


def project(job, data, peers, now):
    status = job["status"]
    phases = []
    entered = {}
    remaining = None
    source = None
    note = None
    phase_at = None
    if data and data["events"]:
        current, note, phase_at = data["events"][-1]
        entered = {phase: at for phase, _, at in data["events"]}
        label = PHASE_LABELS[current]
        source = "agent" if current in AGENT_PHASES else "worker"
        for key in plan(data["route"], entered):
            state = "entered" if key in entered else "pending"
            if key == current:
                state = "active" if status in ("running", "cancelling") else "entered"
            phases.append({"label": PHASE_LABELS[key], "state": state, "entered_at": entered.get(key)})
        if status == "running":
            remaining = eta(data, peers, now)
    elif status in ("running", "cancelling"):
        label = job_events.format_log(store.JOBS / job["id"] / "output/log")["stage"] or "等待阶段记录"
    else:
        label = "排队等待" if status == "queued" else None
        if status != "queued":
            note = "历史任务未记录 Skill 阶段"
    return {k:job[k] for k in ("id","subject","status","created","deadline","nodes","message")} | {
        "phase":label, "phase_at":phase_at, "source":source, "note":note, "phases":phases,
        "route":data["route"] if data else None, "eta":remaining,
        "finished":data.get("finished") if data else None,
        "started":min(entered.values()) if entered else None,
    }
