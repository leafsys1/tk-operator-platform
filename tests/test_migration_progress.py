from control import migration_progress


def record(phases, finished=None, key="hardware", route="agent"):
    return dict(key=key, route=route, events=[[p, p, t] for p, t in phases], finished=finished)


def test_eta_uses_same_route_environment_and_reported_stage():
    current = record([("profile", 10), ("probe", 20), ("triage", 30), ("probe", 40)])
    peers = [record([("probe", 1), ("triage", 2), ("probe", 10)], finished=10 + n)
             for n in [80, 90, 100]]
    peers += [record([("probe", 1)], finished=9000, key="other"),
              record([("probe", 1)], finished=9000, route="replay")]
    assert migration_progress.eta(current, peers, 60) == {"seconds": 70, "samples": 3}
    assert migration_progress.eta(current, peers, 140) == {"seconds": None, "samples": 3}
    assert migration_progress.eta(current, peers[1:], 60) is None


def test_agent_fallback_and_replay_paths_preserve_actual_observations():
    direct = migration_progress.plan("replay", {"replay"})
    fallback = migration_progress.plan("agent", {"replay", "profile"})
    assert "profile" not in direct and "verify" not in direct
    assert fallback.index("replay") < fallback.index("profile") < fallback.index("verify")
