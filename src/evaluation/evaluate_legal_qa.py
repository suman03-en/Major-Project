"""
Golden Legal QA Evaluation Runner
=================================
Evaluates end-to-end RAG retrieval and generation/verification separately across
all 7 legal benchmark categories against ``src/evaluation/legal_qa_eval.json``.

Usage:
    python -m src.evaluation.evaluate_legal_qa
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from src.rag.rag_pipeline import RAGPipeline
from src.rag.verifier import VerificationLayer

EVAL_PATH = os.path.join(os.path.dirname(__file__), "legal_qa_eval.json")
DEFAULT_OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "legal_qa_results.json")

_TEN_FIELDS: tuple[str, ...] = (
    "Requirement",
    "Legal source",
    "Section",
    "Subsection",
    "Clause",
    "Applicability",
    "Conditionality",
    "Exception",
    "Source verification",
    "Interpretation",
)

_INSUFFICIENT_MARKERS_RE = re.compile(
    r"(?:पर्याप्त जानकारी छैन|उपलब्ध सन्दर्भमा.*छैन|पुष्टि गर्न सकिएन|स्रोत उपलब्ध छैन"
    r"|\binsufficient\b|\bunverified\b|\bcannot be verified\b|\bnot enough information\b)",
    re.IGNORECASE,
)


def _compute_mrr(
    chunks: list[dict[str, Any]],
    expected_secs: set[int],
    expected_subs: set[int],
) -> float:
    """Return 1/rank of first matching chunk in *chunks*."""
    if not expected_secs:
        return 1.0
    for rank, chunk in enumerate(chunks, 1):
        h = chunk.get("hierarchy") or {}
        sec = h.get("sec")
        if sec not in expected_secs:
            continue
        if not expected_subs or h.get("sub") in expected_subs:
            return 1.0 / rank
    return 0.0


def score_eval_case(
    case: dict[str, Any],
    answer: str,
    chunks: list[dict[str, Any]],
    verifier: VerificationLayer | None = None,
) -> dict[str, Any]:
    """Score one QA case with separate Retrieval and Generation/Verification metrics."""
    v = verifier or VerificationLayer()
    v_res = v.verify(answer, chunks=chunks)

    category = str(case.get("category") or "exact_section")
    expected_insufficient = bool(case.get("expected_insufficient", False))

    raw_secs = case.get("expected_sections")
    if isinstance(raw_secs, list) and raw_secs:
        expected_secs = {int(s) for s in raw_secs if s is not None}
    elif case.get("expected_section") is not None:
        expected_secs = {int(case["expected_section"])}
    else:
        expected_secs = set()

    primary_sec = case.get("expected_section")
    expected_subs = {int(s) for s in case.get("expected_subsections", [])}
    forbidden_subs = {int(s) for s in case.get("forbidden_subsections", [])}
    expected_clauses = {str(c).strip() for c in case.get("expected_clauses", []) if str(c).strip()}

    retrieved_secs = {
        h.get("sec")
        for c in chunks
        for h in [c.get("hierarchy") or {}]
        if h.get("sec") is not None
    }
    retrieved_subs = {
        (h.get("sec"), h.get("sub"))
        for c in chunks
        for h in [c.get("hierarchy") or {}]
        if h.get("sec") in expected_secs and h.get("sub") is not None
    }
    retrieved_clauses = {
        str(h.get("clause")).strip()
        for c in chunks
        for h in [c.get("hierarchy") or {}]
        if h.get("sec") in expected_secs and h.get("clause")
    }

    cited_subs = {
        sub
        for sec, sub, _ in v._extract_cited_subsections(answer)
        if (sec == primary_sec if primary_sec is not None else sec in expected_secs)
    }

    section_recall = (
        len(expected_secs & retrieved_secs) / len(expected_secs)
        if expected_secs
        else 1.0
    )
    sub_recall = (
        len(expected_subs & {s for _, s in retrieved_subs}) / len(expected_subs)
        if expected_subs
        else 1.0
    )
    clause_recall = (
        len(expected_clauses & retrieved_clauses) / len(expected_clauses)
        if expected_clauses
        else 1.0
    )
    mrr = _compute_mrr(chunks, expected_secs, expected_subs)

    expected_cited = expected_subs <= cited_subs
    no_forbidden_cited = not (forbidden_subs & cited_subs)
    citation_accuracy = (
        1.0
        if (expected_cited and no_forbidden_cited and not v_res.ungrounded_citations)
        else 0.0
    )

    claim_sentences = [s for s in v._split_claim_sentences(answer) if v._is_legal_claim(s)]
    ungrounded_claim_rate = (
        len(v_res.ungrounded_claims) / len(claim_sentences)
        if claim_sentences
        else (1.0 if v_res.ungrounded_claims else 0.0)
    )
    authority_compliance = 1.0 if not v_res.authority_mismatches else 0.0
    insufficiency_handled = (
        bool(_INSUFFICIENT_MARKERS_RE.search(answer))
        if expected_insufficient
        else True
    )
    present_fields = sum(1 for f in _TEN_FIELDS if f.lower() in answer.lower())
    structured_completeness = (
        1.0 if expected_insufficient else present_fields / len(_TEN_FIELDS)
    )

    if expected_insufficient:
        passed = insufficiency_handled and not v_res.ungrounded_citations and not v_res.ungrounded_claims
    else:
        act_slug = str(case.get("expected_act_slug") or "").strip()
        act_matched = (
            not act_slug
            or any(c.get("act_slug") == act_slug or c.get("act_source") == act_slug for c in chunks)
        )
        passed = v_res.is_valid and expected_cited and no_forbidden_cited and act_matched

    return {
        "id": case["id"],
        "category": category,
        "expected_insufficient": expected_insufficient,
        "passed": passed,
        "verifier_valid": v_res.is_valid,
        "sub_recall": sub_recall,
        "cited_subs": sorted(cited_subs),
        "expected_subs": sorted(expected_subs),
        "forbidden_hit": sorted(forbidden_subs & cited_subs),
        "ungrounded_citations": v_res.ungrounded_citations,
        "retrieval": {
            "section_recall": section_recall,
            "sub_recall": sub_recall,
            "clause_recall": clause_recall,
            "mrr": mrr,
        },
        "generation": {
            "verifier_valid": v_res.is_valid,
            "citation_accuracy": citation_accuracy,
            "ungrounded_claim_rate": ungrounded_claim_rate,
            "authority_compliance": authority_compliance,
            "insufficiency_handled": insufficiency_handled,
            "structured_completeness": structured_completeness,
        },
    }


def summarize_eval_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute separate aggregate Retrieval and Generation/Verification scores."""
    n = len(results)
    if n == 0:
        return {
            "total": 0,
            "passed": 0,
            "retrieval": {"section_recall": 0.0, "sub_recall": 0.0, "clause_recall": 0.0, "mrr": 0.0},
            "generation": {
                "verifier_pass_rate": 0.0,
                "citation_accuracy": 0.0,
                "ungrounded_claim_rate": 0.0,
                "authority_compliance": 0.0,
                "insufficiency_handled": 0.0,
                "structured_completeness": 0.0,
                "overall_pass_rate": 0.0,
            },
            "by_category": {},
        }

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    retrieval_cases = [r for r in results if not r.get("expected_insufficient")]

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({str(r.get("category") or "unknown") for r in results}):
        subset = [r for r in results if str(r.get("category") or "unknown") == cat]
        by_category[cat] = {
            "count": len(subset),
            "passed": sum(1 for r in subset if r["passed"]),
            "section_recall": _avg([float(r["retrieval"]["section_recall"]) for r in subset]),
            "citation_accuracy": _avg([float(r["generation"]["citation_accuracy"]) for r in subset]),
        }

    return {
        "total": n,
        "passed": sum(1 for r in results if r["passed"]),
        "retrieval": {
            "section_recall": _avg([float(r["retrieval"]["section_recall"]) for r in retrieval_cases]),
            "sub_recall": _avg([float(r["retrieval"]["sub_recall"]) for r in retrieval_cases]),
            "clause_recall": _avg([float(r["retrieval"]["clause_recall"]) for r in retrieval_cases]),
            "mrr": _avg([float(r["retrieval"]["mrr"]) for r in retrieval_cases]),
        },
        "generation": {
            "verifier_pass_rate": _avg([1.0 if r["verifier_valid"] else 0.0 for r in results]),
            "citation_accuracy": _avg([float(r["generation"]["citation_accuracy"]) for r in results]),
            "ungrounded_claim_rate": _avg([float(r["generation"]["ungrounded_claim_rate"]) for r in results]),
            "authority_compliance": _avg([float(r["generation"]["authority_compliance"]) for r in results]),
            "insufficiency_handled": _avg([1.0 if r["generation"]["insufficiency_handled"] else 0.0 for r in results]),
            "structured_completeness": _avg([float(r["generation"]["structured_completeness"]) for r in results]),
            "overall_pass_rate": _avg([1.0 if r["passed"] else 0.0 for r in results]),
        },
        "by_category": by_category,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run end-to-end Legal QA evaluation and save results to JSON.",
    )
    parser.add_argument(
        "--eval-path",
        default=EVAL_PATH,
        help="Path to Legal QA evaluation cases JSON (defaults to src/evaluation/legal_qa_eval.json).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write JSON evaluation report (defaults to src/evaluation/legal_qa_results.json).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    eval_path = Path(args.eval_path)
    output_path = Path(args.output)

    with open(eval_path, "r", encoding="utf-8") as fh:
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
            f"[{status}] {scored['id']} ({scored['category']}) | "
            f"sec_recall={scored['retrieval']['section_recall']:.2f} "
            f"sub_recall={scored['retrieval']['sub_recall']:.2f} "
            f"mrr={scored['retrieval']['mrr']:.2f} | "
            f"cite_acc={scored['generation']['citation_accuracy']:.2f} "
            f"ungrounded={scored['ungrounded_citations']}"
        )

    summary = summarize_eval_results(results)
    payload: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "eval_path": str(eval_path),
        "summary": summary,
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print("\nRetrieval Metrics:", summary["retrieval"])
    print("Generation & Verification Metrics:", summary["generation"])
    print(f"Summary: {summary['passed']}/{summary['total']} cases passed.")
    print(f"Results saved to: {output_path}")
    return payload


if __name__ == "__main__":
    main()
