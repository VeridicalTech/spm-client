from spm_client.memory import _to_recall


def test_empty_recall_keeps_the_plane_state():
    result = _to_recall(
        {
            "answer": "",
            "evidence_count": 0,
            "gate_reason": "no_candidate",
            "evidence_refs": [],
            "memory_state": "empty",
        }
    )
    assert result.memory_state == "empty"
    assert result.supported is False
    assert result.evidence == ()


def test_recalled_result_carries_its_refs():
    result = _to_recall(
        {
            "answer": "Friday.",
            "gate_reason": "passed",
            "memory_state": "recalled",
            "evidence_refs": [{"source_id": "src-1", "read_token": "tok-1"}],
            "evidence_decision": {"status": "supported"},
        }
    )
    assert result.supported is True
    assert result.memory_state == "recalled"
    assert [(ref.source_id, ref.read_token) for ref in result.evidence] == [("src-1", "tok-1")]


def test_missing_state_is_empty_not_unknown_keyword():
    result = _to_recall({"answer": "", "evidence_refs": []})
    assert result.memory_state == ""
    assert result.status == "unknown"
