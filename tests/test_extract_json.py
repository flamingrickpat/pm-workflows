"""Terminal report extraction must preserve the whole submitted object."""
import json

from pm_workflows.drivers.common import extract_json


def test_last_object_keeps_nested_conditions_and_quoted_braces() -> None:
    report = {
        "status": "complete",
        "summary": 'A sign reads "{" and another says "}".',
        "conditions": [{"kind": "block", "positions": [{"x": 28, "y": 62, "z": -131}]}],
    }
    raw = json.dumps(report)
    assert extract_json(raw) == report
    assert extract_json('Draft {"status":"blocked"}\nFinal ' + raw + "\nDone.") == report
    assert extract_json("Report\n```json\n" + raw + "\n```") == report


def test_skip_prose_braces_without_losing_a_later_report() -> None:
    assert extract_json('Use {x, y, z}. Result {"status":"ready"}') == {"status": "ready"}
    assert extract_json("plain text {no report}") is None


def test_last_report_wins_across_fences() -> None:
    draft = '```json\n{"status":"blocked"}\n```'
    final = '{"status":"ready"}'
    for suffix in (final, f"```json\n{final}\n```", f"```\n{final}\n```"):
        assert extract_json(f"{draft}\nFinal\n{suffix}") == {"status": "ready"}


def test_repair_enclosing_report_before_nested_coordinates(caplog) -> None:
    raw = """{status: 'ready', 'summary': 'a } sign', 'pos': {"x":1},}"""
    expected = {"status": "ready", "summary": "a } sign", "pos": {"x": 1}}
    assert extract_json(f"Draft {{}}\n```json\n{raw}\n```") == expected
    assert "Repaired malformed JSON" in caplog.text
    assert "a } sign" not in caplog.text
    caplog.clear()
    assert extract_json(json.dumps(expected)) == expected
    assert not caplog.records


def test_reject_incomplete_reports_and_nested_fragments() -> None:
    for raw in (
        '{"status":"complete","summary":',
        '{"status":"complete","summary":}',
        '{"status":"complete","summary":"unfinished}',
        '{"status":"complete","pos":{"x":1}',
        '{"status":"complete","items":[{"x":1}}',
        '[{"status":"complete"}]',
        '[0, {"status":"complete"}]',
    ):
        assert extract_json(raw) is None, raw
