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
