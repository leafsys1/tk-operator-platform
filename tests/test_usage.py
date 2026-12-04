import json

from control import usage


def test_streamed_usage_across_boundaries():
    stream = usage.ResponseUsage(True)
    payload = (b'event: message_start\r\ndata: {"type":"message_start","message":{"usage":{"input_tokens":11,'
               b'"cache_read_input_tokens":3,"output_tokens":1}}}\r\n\r\n'
               b'data: {"type":"message_delta","usage":{"output_tokens":9}}\r\n\r\n')
    for start in range(0, len(payload), 7):
        stream.feed(payload[start:start+7])
    stream.line()
    assert (stream.input, stream.output) == (14, 9)
    raw = b'{"usage":{"prompt_tokens":0,"completion_tokens":8}}'
    for streaming, body in [(False, raw), (True, b'data: ' + raw + b'\n\ndata: [DONE]\n\n')]:
        meter = usage.ResponseUsage(streaming)
        meter.feed(body[:17])
        meter.feed(body[17:])
        meter.line()
        assert (meter.input, meter.output) == (0, 8)


def test_durable_meter_takes_precedence_over_legacy_steps(tmp_path):
    rows = [{"id":"a","tool":"model"}, {"id":"b","tool":"operator"}]
    for row in rows:
        folder = tmp_path / row["id"] / "output"
        folder.mkdir(parents=True)
        step = {"type":"status","phase":"step_end","usage":{"inputTokens":12,"outputTokens":3}}
        (folder / "log").write_text(json.dumps(step) + "\n")
    ledger = usage.Ledger(tmp_path / "a/output/usage.json")
    ledger.update(calls=2)
    ledger.update(tokens_in=18,tokens_out=5,reported=1)
    result = usage.summarize(rows,tmp_path,tmp_path / "archive")["groups"]
    assert result["model"] == dict(calls=2,tokens_in=18,tokens_out=5,reported=1,historical_steps=0,missing_jobs=0)
    assert result["operator"] == dict(calls=1,tokens_in=12,tokens_out=3,reported=1,historical_steps=1,missing_jobs=0)
