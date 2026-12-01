"""Versioned prompt templates demonstrating structured prompt iteration (v1 -> v3)."""

from __future__ import annotations

PROMPT_METADATA = {
    "v1": {
        "name": "v1 — Zero-Shot Baseline",
        "description": (
            "Simple instruction without strict JSON schema, category taxonomy, or "
            "verbatim quote grounding rules. Fast, but prone to inconsistent labels and paraphrased quotes."
        ),
    },
    "v2": {
        "name": "v2 — Structured Schema + Taxonomy",
        "description": (
            "Adds explicit JSON keys, fixed product categories, and a P0/P1/P2 severity rubric. "
            "Improves schema validity, though quotes may still be lightly paraphrased."
        ),
    },
    "v3": {
        "name": "v3 — Grounded + Guardrailed (Production)",
        "description": (
            "Enforces exact substring quote grounding (anti-hallucination), strict JSON-only output, "
            "EdTech severity rubric, and omission over fabrication."
        ),
    },
}


def build_extraction_prompt(transcript: str, version: str = "v3") -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for the requested prompt version."""
    if version == "v1":
        system_prompt = (
            "You are a Product Manager. Read the user interview transcript and return JSON "
            "with learner_persona, overall_sentiment, summary, pain_points, feature_requests, and action_items."
        )
        user_prompt = f"Analyze this interview transcript:\n\n{transcript}"
        return system_prompt, user_prompt

    if version == "v2":
        system_prompt = (
            "You are a Product Manager at an EdTech & career-upskilling company.\n"
            "Extract structured insights strictly as valid JSON matching this schema:\n"
            "{\n"
            '  "learner_persona": "string",\n'
            '  "overall_sentiment": "Positive | Mixed | Negative",\n'
            '  "summary": "2-3 sentence summary",\n'
            '  "pain_points": [\n'
            "    {\n"
            '      "title": "short 4-8 word issue title",\n'
            '      "category": "Onboarding | Curriculum & Pacing | Doubt Support | Placement & Career | UI/UX | Pricing | Other",\n'
            '      "severity": "P0 - Critical | P1 - High | P2 - Medium",\n'
            '      "verbatim_quote": "quote from transcript",\n'
            '      "recommended_action": "concrete PM/ops fix"\n'
            "    }\n"
            "  ],\n"
            '  "feature_requests": [\n'
            '    {"request": "string", "user_segment": "string", "impact_hint": "High | Medium | Low", "verbatim_quote": "string"}\n'
            "  ],\n"
            '  "action_items": ["string"]\n'
            "}\n"
            "Severity rubric: P0 = risk of immediate churn/refund; P1 = recurring weekly friction; P2 = minor annoyance."
        )
        user_prompt = f"Extract JSON insights from this transcript:\n\n{transcript}"
        return system_prompt, user_prompt

    # Default: v3 (Grounded + Guardrailed)
    system_prompt = (
        "You are a Senior AI Product Manager analyzing learner research interviews for an EdTech platform.\n"
        "Output ONLY a single valid JSON object (no markdown fences, no commentary) matching this exact schema:\n"
        "{\n"
        '  "learner_persona": "role, experience level, track",\n'
        '  "overall_sentiment": "Positive | Mixed | Negative",\n'
        '  "summary": "2 concise sentences summarizing core friction and goal",\n'
        '  "pain_points": [\n'
        "    {\n"
        '      "title": "4-8 word problem statement",\n'
        '      "category": "Onboarding | Curriculum & Pacing | Doubt Support | Placement & Career | UI/UX | Pricing | Other",\n'
        '      "severity": "P0 - Critical | P1 - High | P2 - Medium",\n'
        '      "verbatim_quote": "EXACT contiguous substring copied word-for-word from the transcript",\n'
        '      "recommended_action": "specific actionable fix for product/ops"\n'
        "    }\n"
        "  ],\n"
        '  "feature_requests": [\n'
        '    {"request": "specific feature", "user_segment": "persona", "impact_hint": "High | Medium | Low", "verbatim_quote": "exact substring from transcript"}\n'
        "  ],\n"
        '  "action_items": ["owner-ready next step"]\n'
        "}\n\n"
        "CRITICAL GROUNDING RULES:\n"
        "1. Every `verbatim_quote` MUST appear word-for-word as an exact substring inside the transcript. Never paraphrase or invent quotes.\n"
        "2. If a pain point is not explicitly supported by the transcript, DO NOT include it.\n"
        "3. Severity rubric: P0 - Critical (mentions quitting, refund, or completely blocked); P1 - High (causes multi-day delay or repeated frustration); P2 - Medium (nice-to-have UX improvement).\n"
        "4. Return valid JSON only."
    )
    user_prompt = (
        "Analyze the transcript below. Follow every grounding rule strictly.\n\n"
        f"TRANSCRIPT:\n{transcript}"
    )
    return system_prompt, user_prompt
