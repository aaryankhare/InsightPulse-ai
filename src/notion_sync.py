"""Notion Database export & Markdown formatter for PM handoff."""

from __future__ import annotations

from typing import Any
import requests

from src.schemas import TranscriptInsight


def insight_to_markdown(insight: TranscriptInsight) -> str:
    """Format a TranscriptInsight into clean Markdown ready for Notion or PRDs."""
    lines = [
        f"# Interview Synthesis — {insight.interview_id}",
        f"- **Persona:** {insight.learner_persona}",
        f"- **Sentiment:** {insight.overall_sentiment}",
        f"- **Prompt / Provider:** `{insight.prompt_version}` via `{insight.provider}` ({insight.latency_ms} ms)",
        "",
        "## Executive Summary",
        insight.summary,
        "",
        "## Pain Points",
    ]
    for pp in insight.pain_points:
        lines.extend(
            [
                f"### [{pp.severity}] {pp.title} (`{pp.category}`)",
                f"> \"{pp.verbatim_quote}\"",
                f"- **Recommended Action:** {pp.recommended_action}",
                "",
            ]
        )

    if insight.feature_requests:
        lines.append("## Feature Requests")
        for fr in insight.feature_requests:
            lines.append(
                f"- **{fr.request}** *(Segment: {fr.user_segment} | Impact: {fr.impact_hint})*"
            )
        lines.append("")

    if insight.action_items:
        lines.append("## Next Action Items")
        for act in insight.action_items:
            lines.append(f"- [ ] {act}")

    return "\n".join(lines)


def build_notion_payload(insight: TranscriptInsight, database_id: str) -> dict[str, Any]:
    """Construct a Notion API v1/pages request body."""
    children: list[dict[str, Any]] = [
        {
            "object": "block",
            "type": "callout",
            "callout": {
                "rich_text": [{"type": "text", "text": {"content": insight.summary[:1800]}}],
            },
        }
    ]
    for pp in insight.pain_points:
        children.append(
            {
                "object": "block",
                "type": "bulleted_list_item",
                "bulleted_list_item": {
                    "rich_text": [
                        {
                            "type": "text",
                            "text": {
                                "content": (
                                    f"[{pp.severity} | {pp.category}] {pp.title} — "
                                    f"\"{pp.verbatim_quote[:300]}\" -> Action: {pp.recommended_action}"
                                )[:1900]
                            },
                        }
                    ]
                },
            }
        )

    return {
        "parent": {"database_id": database_id or "YOUR_NOTION_DATABASE_ID"},
        "properties": {
            "Name": {
                "title": [
                    {
                        "text": {
                            "content": f"{insight.interview_id}: {insight.learner_persona}"[:200]
                        }
                    }
                ]
            },
            "Sentiment": {"select": {"name": insight.overall_sentiment}},
        },
        "children": children,
    }


def push_to_notion(
    insight: TranscriptInsight,
    notion_token: str,
    database_id: str,
) -> dict[str, Any]:
    """Create a Notion page inside the configured research database."""
    if not notion_token.strip() or not database_id.strip():
        raise ValueError("Both Notion Integration Token and Database ID are required.")

    payload = build_notion_payload(insight, database_id.strip())
    resp = requests.post(
        "https://api.notion.com/v1/pages",
        headers={
            "Authorization": f"Bearer {notion_token.strip()}",
            "Content-Type": "application/json",
            "Notion-Version": "2022-06-28",
        },
        json=payload,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()
