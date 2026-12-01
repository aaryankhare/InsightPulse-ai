"""Automated AI evaluation harness comparing prompt versions v1, v2, and v3."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import re

from src.llm_pipeline import extract_insights
from src.schemas import TranscriptInsight


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_quote_grounded(quote: str, transcript: str) -> bool:
    """Return True if quote appears verbatim (whitespace-normalized) in source transcript."""
    q = _normalize_ws(quote)
    t = _normalize_ws(transcript)
    return len(q) >= 8 and q in t


@dataclass
class EvalRow:
    interview_id: str
    prompt_version: str
    schema_valid: bool
    quote_grounding_rate: float
    category_recall: float
    pain_points_found: int
    latency_ms: int
    fallback_used: bool


def score_insight(insight: TranscriptInsight, item: dict) -> EvalRow:
    """Evaluate one extracted insight against ground truth and anti-hallucination checks."""
    transcript = item["transcript"]
    gt = item["ground_truth"]

    if insight.pain_points:
        grounded_count = sum(
            1 for pp in insight.pain_points if is_quote_grounded(pp.verbatim_quote, transcript)
        )
        quote_rate = grounded_count / len(insight.pain_points)
    else:
        quote_rate = 0.0

    expected_cats = set(gt["categories"])
    found_cats = {pp.category for pp in insight.pain_points}
    cat_recall = len(expected_cats & found_cats) / max(len(expected_cats), 1)

    return EvalRow(
        interview_id=item["id"],
        prompt_version=insight.prompt_version,
        schema_valid=True,
        quote_grounding_rate=round(quote_rate * 100, 1),
        category_recall=round(cat_recall * 100, 1),
        pain_points_found=len(insight.pain_points),
        latency_ms=insight.latency_ms,
        fallback_used=insight.fallback_used,
    )


def run_benchmark(
    samples: list[dict],
    *,
    versions: tuple[str, ...] = ("v1", "v2", "v3"),
    provider: str = "demo",
    api_key: str = "",
) -> dict[str, dict]:
    """Run all interviews across selected prompt versions and aggregate metrics."""
    summary: dict[str, dict] = {}
    for ver in versions:
        rows: list[EvalRow] = []
        for item in samples:
            try:
                insight = extract_insights(
                    item["transcript"],
                    interview_id=item["id"],
                    prompt_version=ver,
                    provider=provider,
                    api_key=api_key,
                )
                rows.append(score_insight(insight, item))
            except Exception:
                rows.append(
                    EvalRow(
                        interview_id=item["id"],
                        prompt_version=ver,
                        schema_valid=False,
                        quote_grounding_rate=0.0,
                        category_recall=0.0,
                        pain_points_found=0,
                        latency_ms=0,
                        fallback_used=True,
                    )
                )

        n = max(len(rows), 1)
        summary[ver] = {
            "prompt_version": ver,
            "samples": len(rows),
            "schema_validity_pct": round(sum(r.schema_valid for r in rows) * 100 / n, 1),
            "quote_grounding_pct": round(sum(r.quote_grounding_rate for r in rows) / n, 1),
            "category_recall_pct": round(sum(r.category_recall for r in rows) / n, 1),
            "avg_latency_ms": round(sum(r.latency_ms for r in rows) / n, 1),
            "rows": rows,
        }
    return summary


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parent.parent / "data" / "sample_transcripts.json"
    samples = json.loads(data_path.read_text(encoding="utf-8"))
    results = run_benchmark(samples)
    for ver, stats in results.items():
        print(
            f"[{ver}] Schema Valid: {stats['schema_validity_pct']}% | "
            f"Quote Grounding: {stats['quote_grounding_pct']}% | "
            f"Category Recall: {stats['category_recall_pct']}% | "
            f"Avg Latency: {stats['avg_latency_ms']}ms"
        )
