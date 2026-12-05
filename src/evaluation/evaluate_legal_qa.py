"""
Golden Legal QA Evaluation Runner
=================================
Evaluates end-to-end RAG retrieval, exact Section/Subsection citation grounding,
and VerificationLayer accuracy against ``src/evaluation/legal_qa_eval.json``.

Usage:
    python -m src.evaluation.evaluate_legal_qa
"""

from __future__ import annotations

import json
import os
from typing import Any

from src.rag.rag_pipeline import RAGPipeline
from src.rag.verifier import VerificationLayer

EVAL_PATH = os.path.join(os.path.dirname(__file__), "legal_qa_eval.json")


def score_eval_case(
    case: dict[str, Any],
    answer: str,
    chunks: list[dict[str, Any]],
    verifier: VerificationLayer | None = None,
) -> dict[str, Any]:
    """Score one QA case for retrieval recall, citation accuracy, and verification pass."""
    v = verifier or VerificationLayer()
    v_res = v.verify(answer, chunks=chunks)

    expected_sec = case["expected_section"]
    expected_subs = set(case.get("expected_subsections", []))
    forbidden_subs = set(case.get("forbidden_subsections", []))

    retrieved_subs = {
        (h.get("sec"), h.get("sub"))
        for c in chunks
        for h in [c.get("hierarchy") or {}]
        if h.get("sec") == expected_sec and h.get("sub") is not None
    }
    cited_subs = {
        sub for sec, sub, _ in v._extract_cited_subsections(answer) if sec == expected_sec
    }

    sub_recall = (
        len(expected_subs & {s for _, s in retrieved_subs}) / len(expected_subs)
        if expected_subs
        else 1.0
    )
    expected_cited = expected_subs <= cited_subs
    no_forbidden_cited = not (forbidden_subs & cited_subs)

    return {
        "id": case["id"],
        "passed": v_res.is_valid and expected_cited and no_forbidden_cited,
        "verifier_valid": v_res.is_valid,
        "sub_recall": sub_recall,
        "cited_subs": sorted(cited_subs),
        "expected_subs": sorted(expected_subs),
        "forbidden_hit": sorted(forbidden_subs & cited_subs),
        "ungrounded_citations": v_res.ungrounded_citations,
    }


def main() -> None:
    with open(EVAL_PATH, "r", encoding="utf-8") as fh:
        cases = json.load(fh)

    rag = RAGPipeline()
    results = []
    for case in cases:
        res = rag.answer(case["query"])
        if isinstance(res, dict):
            answer = str(res.get("answer", ""))
            chunks = list(res.get("chunks") or [])
        else:
            answer, chunks = str(res), []
        scored = score_eval_case(case, answer, chunks, verifier=rag.verifier)
        results.append(scored)
        status = "PASS" if scored["passed"] else "FAIL"
        print(
            f"[{status}] {scored['id']} | sub_recall={scored['sub_recall']:.2f} "
            f"| cited={scored['cited_subs']} expected={scored['expected_subs']} "
            f"| ungrounded={scored['ungrounded_citations']}"
        )

    passed = sum(1 for r in results if r["passed"])
    print(f"\nSummary: {passed}/{len(results)} cases passed.")


if __name__ == "__main__":
    main()
