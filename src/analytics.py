"""Cross-interview PM aggregation, priority scoring, and weekly digest export."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.evals import is_quote_grounded
from src.schemas import TranscriptInsight

SEVERITY_WEIGHTS: dict[str, int] = {
    "P0 - Critical": 3,
    "P1 - High": 2,
    "P2 - Medium": 1,
}


def aggregate_insights(
    insights: list[TranscriptInsight],
    transcripts_by_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Aggregate multiple TranscriptInsight objects into PM priority metrics and tables."""
    transcripts_by_id = transcripts_by_id or {}

    backlog_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    cat_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "Category": "",
            "P0 - Critical": 0,
            "P1 - High": 0,
            "P2 - Medium": 0,
            "Total Issues": 0,
            "Priority Score": 0,
            "Interview IDs": set(),
        }
    )

    grounded_total = 0
    pain_total = 0
    p0_count = 0
    p1_count = 0
    p2_count = 0
    negative_count = 0

    for ins in insights:
        if ins.overall_sentiment == "Negative":
            negative_count += 1
        src = transcripts_by_id.get(ins.interview_id, "")

        for pp in ins.pain_points:
            pain_total += 1
            weight = SEVERITY_WEIGHTS.get(pp.severity, 1)
            if pp.severity == "P0 - Critical":
                p0_count += 1
            elif pp.severity == "P1 - High":
                p1_count += 1
            else:
                p2_count += 1

            is_grounded = is_quote_grounded(pp.verbatim_quote, src) if src else True
            if is_grounded:
                grounded_total += 1

            bucket = cat_stats[pp.category]
            bucket["Category"] = pp.category
            bucket[pp.severity] += 1
            bucket["Total Issues"] += 1
            bucket["Priority Score"] += weight
            bucket["Interview IDs"].add(ins.interview_id)

            backlog_rows.append(
                {
                    "Interview ID": ins.interview_id,
                    "Persona": ins.learner_persona,
                    "Severity": pp.severity,
                    "Category": pp.category,
                    "Issue": pp.title,
                    "Verbatim Quote": pp.verbatim_quote,
                    "Recommended Action": pp.recommended_action,
                    "Quote Verified": "Yes" if is_grounded else "Unverified",
                    "_weight": weight,
                }
            )

        for fr in ins.feature_requests:
            feature_rows.append(
                {
                    "Interview ID": ins.interview_id,
                    "Request": fr.request,
                    "User Segment": fr.user_segment,
                    "Impact": fr.impact_hint,
                }
            )

    backlog_rows.sort(key=lambda r: (-r["_weight"], r["Category"], r["Interview ID"]))
    for row in backlog_rows:
        row.pop("_weight", None)

    category_rows = []
    for data in cat_stats.values():
        category_rows.append(
            {
                "Category": data["Category"],
                "P0 - Critical": data["P0 - Critical"],
                "P1 - High": data["P1 - High"],
                "P2 - Medium": data["P2 - Medium"],
                "Total Issues": data["Total Issues"],
                "Interviews Affected": len(data["Interview IDs"]),
                "Priority Score": data["Priority Score"],
            }
        )
    category_rows.sort(key=lambda r: (-r["Priority Score"], -r["Total Issues"], r["Category"]))

    grounding_rate = round((grounded_total / pain_total) * 100, 1) if pain_total else 0.0

    return {
        "total_interviews": len(insights),
        "total_pain_points": pain_total,
        "p0_count": p0_count,
        "p1_count": p1_count,
        "p2_count": p2_count,
        "negative_count": negative_count,
        "grounding_rate_pct": grounding_rate,
        "category_rows": category_rows,
        "backlog_rows": backlog_rows,
        "feature_rows": feature_rows,
    }


def portfolio_to_markdown(
    insights: list[TranscriptInsight],
    transcripts_by_id: dict[str, str] | None = None,
) -> str:
    """Export a weekly cross-interview PM research digest in Markdown."""
    agg = aggregate_insights(insights, transcripts_by_id=transcripts_by_id)
    lines = [
        "# Weekly User Research Synthesis Digest",
        "",
        f"- **Interviews Analyzed:** {agg['total_interviews']}",
        f"- **Total Pain Points:** {agg['total_pain_points']} ({agg['p0_count']} P0 Critical, {agg['p1_count']} P1 High, {agg['p2_count']} P2 Medium)",
        f"- **Quote Grounding Rate:** {agg['grounding_rate_pct']}%",
        "",
        "## Top Problem Areas (Ranked by Priority Score)",
    ]
    for cat in agg["category_rows"]:
        lines.append(
            f"- **{cat['Category']}** — Score `{cat['Priority Score']}` "
            f"({cat['Interviews Affected']} interviews, {cat['P0 - Critical']} P0 / {cat['P1 - High']} P1 / {cat['P2 - Medium']} P2)"
        )

    lines.extend(["", "## Prioritized Action Backlog"])
    for item in agg["backlog_rows"]:
        lines.append(
            f"- **[{item['Severity']}] {item['Issue']}** (`{item['Category']}` · {item['Interview ID']})  \n"
            f"  > \"{item['Verbatim Quote']}\"  \n"
            f"  Action: {item['Recommended Action']}"
        )

    if agg["feature_rows"]:
        lines.extend(["", "## Feature Requests"])
        for fr in agg["feature_rows"]:
            lines.append(
                f"- **{fr['Request']}** *(Segment: {fr['User Segment']} | Impact: {fr['Impact']} | Source: {fr['Interview ID']})*"
            )

    return "\n".join(lines)
