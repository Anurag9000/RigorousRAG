#!/usr/bin/env python3
"""Run HotpotQA, 2WikiMultiHopQA or MuSiQue end to end through ingestion and the agent.

Each example's context paragraphs are ingested under a fresh owner, so use a
throwaway data directory. Support is scored at document level: uploaded-document
chunks carry no dataset sentence numbers, so sentence-level support cannot be
measured here and is not reported.

``--system grounded`` uses the strict grounded mode. ``--system dense`` is the
baseline: one dense top-5 retrieval and one model call, never abstaining.
Without a configured model the answer metrics are not meaningful.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _contexts(record: dict, dataset: str) -> list[tuple[str, str]]:
    if dataset == "musique":
        return [
            (p.get("title") or f"paragraph-{p.get('idx', i)}", p.get("paragraph_text", ""))
            for i, p in enumerate(record["paragraphs"])
        ]
    return [(title, " ".join(sentences)) for title, sentences in record["context"]]


def _records(path: str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return parsed["data"] if isinstance(parsed, dict) and "data" in parsed else (
        parsed if isinstance(parsed, list) else [parsed]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--system", choices=["grounded", "dense"], default="grounded")
    parser.add_argument("--model", default=os.getenv("DEFAULT_MODEL", "gpt-4o-mini"))
    args = parser.parse_args()
    os.environ["RIGOROUSRAG_GROUNDED_MODE"] = "strict" if args.system == "grounded" else "off"

    from search_agent import SearchAgent
    from tools.document_service import ingest_and_index
    from tools.models import Citation
    from tools.multihop_datasets import load_multihop_dataset
    from tools.multihop_evaluation import (
        MultiHopEvaluationPrediction,
        aggregate_multihop_metrics,
        evaluate_multihop_example,
    )
    from tools.rag_tool import search_uploaded_docs

    loaded = load_multihop_dataset(
        args.input, dataset=args.dataset, split=args.split, max_examples=args.limit
    )
    records = _records(args.input)[: len(loaded.examples)]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:8]
    metrics = []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as sink:
        for index, (example, record) in enumerate(zip(loaded.examples, records)):
            owner = f"eval-{run_id}-{index}"
            agent = SearchAgent(model=args.model, owner_id=owner)
            titles: dict[str, str] = {}
            with tempfile.TemporaryDirectory() as directory:
                for position, (title, body) in enumerate(_contexts(record, loaded.dataset)):
                    source = Path(directory) / f"context-{position}.txt"
                    source.write_text(f"{title}\n\n{body}\n", encoding="utf-8")
                    indexed = ingest_and_index(str(source), owner_id=owner)
                    titles[indexed.document.id] = title
            if args.system == "grounded":
                answer = agent.run(example.question)
                text, citations = answer.answer, answer.citations
                abstained = bool(answer.metadata.get("abstained"))
                if answer.metadata.get("error_type"):
                    raise SystemExit(f"request failed: {answer.metadata['error_type']}")
            else:
                citations = [
                    c for c in search_uploaded_docs(example.question, owner_id=owner, n_results=5)
                    if isinstance(c, Citation)
                ]
                abstained = False
                text = ""
                if agent.client is not None:
                    passages = "\n\n".join((c.quote or c.snippet or "")[:2000] for c in citations)
                    response = agent.client.chat.completions.create(
                        model=args.model,
                        temperature=0.0,
                        max_tokens=agent.max_response_tokens,
                        messages=[{"role": "user", "content": (
                            f"Answer briefly from these passages.\n\n{passages}\n\n"
                            f"Question: {example.question}"
                        )}],
                    )
                    text = response.choices[0].message.content or ""
            cleaned = "" if abstained else re.sub(r"\s*\[\d+\]", "", text).strip()
            evidence = tuple(
                SimpleNamespace(
                    doc_id=titles.get(c.doc_id, c.doc_id), metadata={},
                    source_id=c.source_id, page_number=None, hop_id=None,
                )
                for c in citations
            )
            facts = tuple(replace(f, locator=None) for f in example.support_facts)
            facts = tuple(dict.fromkeys(facts))
            scored = evaluate_multihop_example(
                replace(example, support_facts=facts),
                MultiHopEvaluationPrediction(cleaned, evidence, abstained),
            )
            metrics.append(scored)
            sink.write(json.dumps({"id": example.example_id, "answer": cleaned,
                                   "abstained": abstained, **asdict(scored)}) + "\n")
    summary = {
        "dataset": loaded.dataset,
        "split": loaded.split,
        "input_sha256": loaded.sha256,
        "system": args.system,
        "model": args.model,
        "model_configured": agent.client is not None,
        "support_level": "document",
        "metrics": asdict(aggregate_multihop_metrics(metrics)),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
