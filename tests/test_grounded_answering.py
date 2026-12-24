from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import grounded_answering as grounded
from tools.adaptive_retrieval import evaluate_evidence
from tools.models import Citation


def _citation(text: str, **metadata) -> Citation:
    return Citation(
        label="[1]", title="doc", url="local://d", source_type="uploaded_document",
        quote=text, snippet=text, source_id=f"s{abs(hash((text, str(metadata))))}", doc_id="d", metadata=metadata,
    )


def test_relative_lexical_score_cannot_make_irrelevant_text_sufficient():
    rows = [
        _citation(f"banana bread recipe number {i}", fused_score=1.0, generation_sequence=1)
        for i in range(5)
    ]
    assert evaluate_evidence(rows).top_score == 1.0
    grounded_signals = evaluate_evidence(rows, query="what is the melting point of tungsten")
    assert grounded_signals.strong_evidence_count == 0
    assert grounded_signals.decision != "sufficient"


def test_relevant_text_keeps_its_score():
    rows = [_citation("The melting point of tungsten is high.", fused_score=0.9)]
    assert evaluate_evidence(rows, query="melting point of tungsten").top_score == 0.9


def _agent(reply: str | None):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def register(incoming, registry, seen):
        for item in incoming:
            copy = item.model_copy()
            copy.label = f"[{len(registry) + 1}]"
            registry.append(copy)

    client = None if reply is None else SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    agent = SimpleNamespace(
        model="m", owner_id="o", client=client, max_response_tokens=200,
        _expansion_model=lambda: "m", _register_citations=register,
    )
    return agent, calls


def _retrieval(monkeypatch, *, abstain: bool, score: float = 0.8):
    result = SimpleNamespace(
        abstain=abstain,
        evidence=(_citation("Tungsten melts at 3422 C."),),
        final_signals=SimpleNamespace(sufficiency=score),
    )
    monkeypatch.setattr(grounded, "search_uploaded_docs_adaptive", lambda *a, **k: result)
    monkeypatch.setattr(grounded, "_trace", lambda _result: [])


def test_abstention_never_calls_the_model(monkeypatch):
    _retrieval(monkeypatch, abstain=True)
    agent, calls = _agent("Invented answer [1]")
    answer = grounded.run_grounded(agent, "q")
    assert answer.answer == grounded.ABSTENTION_TEXT
    assert answer.citations == [] and calls == []
    assert answer.metadata["abstained"] is True


def test_cited_answer_is_returned_without_tools(monkeypatch):
    _retrieval(monkeypatch, abstain=False)
    agent, calls = _agent("It melts at 3422 C [1].")
    answer = grounded.run_grounded(agent, "q")
    assert answer.metadata["abstained"] is False
    assert [c.label for c in answer.citations] == ["[1]"]
    assert "tools" not in calls[0]


@pytest.mark.parametrize("reply", ["It melts at 3422 C.", "Yes [7].", "INSUFFICIENT_EVIDENCE"])
def test_unsupported_drafts_are_withheld(monkeypatch, reply):
    _retrieval(monkeypatch, abstain=False)
    agent, _ = _agent(reply)
    assert grounded.run_grounded(agent, "q").answer == grounded.ABSTENTION_TEXT


def test_retrieval_failure_fails_closed(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(grounded, "search_uploaded_docs_adaptive", boom)
    agent, calls = _agent("answer [1]")
    answer = grounded.run_grounded(agent, "q")
    assert answer.metadata["abstain_reason"] == "request_failed" and calls == []


def test_mistyped_mode_is_an_error(monkeypatch):
    monkeypatch.setenv("RIGOROUSRAG_GROUNDED_MODE", "stict")
    with pytest.raises(ValueError):
        grounded.grounded_mode_enabled()


def test_fitted_calibration_drives_the_gate(monkeypatch, tmp_path):
    rows = [{"question": f"a{i}", "answerable": True, "score": 0.9} for i in range(30)]
    rows += [{"question": f"u{i}", "answerable": False, "score": 0.2} for i in range(30)]
    source, output = tmp_path / "dev.jsonl", tmp_path / "cal.json"
    source.write_text("\n".join(json.dumps(r) for r in rows))
    script = Path(__file__).resolve().parents[1] / "scripts/fit_abstention_calibrator.py"
    subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output", str(output)],
        check=True, capture_output=True,
    )
    monkeypatch.setenv("RIGOROUSRAG_CALIBRATOR_PATH", str(output))
    agent, _ = _agent("Yes [1].")
    _retrieval(monkeypatch, abstain=True, score=0.9)
    assert grounded.run_grounded(agent, "q").metadata["abstained"] is False
    _retrieval(monkeypatch, abstain=False, score=0.2)
    assert grounded.run_grounded(agent, "q").metadata["abstained"] is True


def test_one_passage_retrieved_three_ways_counts_once():
    body = "Eiffel Tower\n\nThe Eiffel Tower is in Paris."
    rows = [
        _citation(body, fused_score=0.94, generation_sequence=1),
        _citation("Eiffel Tower", fused_score=0.94, generation_sequence=1),
        _citation(body, fused_score=0.90),
    ]
    signals = evaluate_evidence(rows, query="where is the Eiffel Tower")
    assert signals.evidence_count == 1
    assert signals.decision != "sufficient"
