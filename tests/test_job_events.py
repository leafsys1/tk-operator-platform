import json

from control.job_events import format_entries


def test_historical_transcript_has_no_fabricated_timestamps_or_raw_agent_payload():
    text = "\n".join([
        "[节点 0 测试机] 已分配卡 [0]",
        "[dsh] 已开始执行",
        '{"type":"thinking","text":"verbose internal text"}',
        '{"type":"tool_call","callId":"1","tool":"bash","input":{"args":"long command"}}',
        '{"type":"tool_result","callId":"1","status":"success","result":"verbose output"}',
        json.dumps({"type": "final", "text": "复验通过\n输出交付物"}, ensure_ascii=False),
    ])
    timeline = format_entries(text)
    assert timeline["stage"] == "Agent 执行"
    assert timeline["started_at"] is None
    assert [row["label"] for row in timeline["entries"]] == [
        "[节点 0 测试机]", "Agent 介入", "Agent 调用", "调用结果", "Agent 总结"]
    assert timeline["entries"][-1]["detail"] == "复验通过\n输出交付物"
    assert all(row["time"] is None for row in timeline["entries"])
    assert "long command" not in str(timeline)


def test_stage_timestamps_and_stable_entry_ids():
    text = '\n'.join([
        '@1796610000000 {"type":"toolchain_stage","phase":"connect","message":"校验节点"}',
        '@1796610001000 {"type":"toolchain_stage","phase":"replay","message":"复现历史方案"}',
        '@1796610002000 复现失败，转入 Agent 适配',
        '@1796610003000 {"type":"toolchain_stage","phase":"verify","message":"复验产物"}',
        '',
    ])
    timeline = format_entries(text)
    assert timeline["started_at"] == 1796610000000
    assert timeline["stage"] == "独立复验"
    assert timeline["entries"] == format_entries(text + "@1796610004000 最新输出\n")["entries"][:-1]
