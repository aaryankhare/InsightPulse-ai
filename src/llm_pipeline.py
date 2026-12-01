"""Multi-provider LLM + Whisper transcription + JSON repair/fallback pipeline."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

import requests

from src.file_ingest import prepare_media_chunks_for_whisper
from src.prompts import build_extraction_prompt
from src.schemas import FeatureRequest, PainPoint, TranscriptInsight


def _strip_json_fences(raw: str) -> str:
    """Extract JSON payload even if wrapped in markdown code fences or prose."""
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def parse_insight_json(
    raw_text: str,
    *,
    interview_id: str,
    prompt_version: str,
    provider: str,
    latency_ms: int,
) -> TranscriptInsight:
    """Parse LLM JSON string into TranscriptInsight with safe fallback repair."""
    candidate = _strip_json_fences(raw_text)
    fallback_used = False
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        # Attempt minimal repair for trailing commas before } or ]
        repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
        data = json.loads(repaired)
        fallback_used = True

    if not isinstance(data, dict):
        raise ValueError("LLM output JSON root must be an object.")

    data.setdefault("interview_id", interview_id)
    data.setdefault("learner_persona", "EdTech Learner")
    data.setdefault("overall_sentiment", "Mixed")
    data.setdefault("summary", "Extracted user research summary from interview transcript.")
    data["prompt_version"] = prompt_version
    data["provider"] = provider
    data["latency_ms"] = latency_ms
    data["fallback_used"] = fallback_used
    return TranscriptInsight.model_validate(data)


def transcribe_audio(
    audio_bytes: bytes,
    filename: str,
    provider: str,
    api_key: str,
    progress_callback: Callable[[int, int], None] | None = None,
) -> str:
    """
    Transcribe audio or video up to 200 MB via Groq or OpenAI Whisper.

    Files larger than 24 MB (or formats like .mov/.mkv/.avi) are automatically
    compressed to mono MP3 and split into Whisper-safe (<25 MB) chunks via FFmpeg.
    """
    if not api_key:
        raise ValueError("An API key for Groq or OpenAI is required to transcribe audio or video.")

    if provider == "groq":
        url = "https://api.groq.com/openai/v1/audio/transcriptions"
        model = "whisper-large-v3-turbo"
    elif provider == "openai":
        url = "https://api.openai.com/v1/audio/transcriptions"
        model = "whisper-1"
    else:
        raise ValueError("Audio transcription is supported with Groq or OpenAI providers.")

    chunks = prepare_media_chunks_for_whisper(audio_bytes, filename)
    parts: list[str] = []
    total = len(chunks)
    for idx, (chunk_name, chunk_bytes) in enumerate(chunks, start=1):
        if progress_callback:
            progress_callback(idx, total)
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (chunk_name, chunk_bytes)},
            data={"model": model},
            timeout=120,
        )
        resp.raise_for_status()
        text = resp.json().get("text", "").strip()
        if text:
            parts.append(text)

    return "\n\n".join(parts)


def _call_openai_compatible(
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=45,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _call_gemini(api_key: str, system_prompt: str, user_prompt: str) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    resp = requests.post(
        url,
        headers={"Content-Type": "application/json"},
        json={
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1},
        },
        timeout=45,
    )
    resp.raise_for_status()
    payload = resp.json()
    return payload["candidates"][0]["content"]["parts"][0]["text"]


# Pre-verified demo extractions for the 6 EdTech interviews (exact substring quotes)
_DEMO_GROUNDED: dict[str, dict[str, Any]] = {
    "INT-001": {
        "learner_persona": "Backend Engineer (3 YOE) — Academy Track",
        "overall_sentiment": "Mixed",
        "summary": "Learner values live instruction quality but risks pausing enrollment due to heavy weekday catch-up recordings and slow late-night TA responses.",
        "pain_points": [
            {
                "title": "Overwhelming catch-up recordings for working learners",
                "category": "Curriculum & Pacing",
                "severity": "P0 - Critical",
                "verbatim_quote": "when I miss a live class, the 2.5-hour recording feels overwhelming to catch up on. Last week I fell three classes behind and seriously thought about pausing the subscription.",
                "recommended_action": "Auto-generate 15-minute AI class recap clips with timestamped concept jumps for missed live sessions.",
            },
            {
                "title": "Overnight TA wait blocks assignment momentum",
                "category": "Doubt Support",
                "severity": "P1 - High",
                "verbatim_quote": "when I get stuck on an assignment test case at 11 PM, waiting until the next afternoon for a TA reply kills my momentum.",
                "recommended_action": "Add an instant Socratic AI hint assistant for late-night debugging before escalating to TAs.",
            },
        ],
        "feature_requests": [
            {
                "request": "Hint-only AI debugging nudge before revealing solutions",
                "user_segment": "Working Professionals",
                "impact_hint": "High",
                "verbatim_quote": "Even a hint-only AI nudge before showing the solution would save me two hours.",
            }
        ],
        "action_items": [
            "Pilot 15-minute live-class summary digests for weekday cohorts.",
            "Prototype Socratic AI hint bot for 10 PM–8 AM assignment doubt spikes.",
        ],
    },
    "INT-002": {
        "learner_persona": "QA Analyst (2 YOE) — DSML Track",
        "overall_sentiment": "Mixed",
        "summary": "Learner understands core coursework but feels anxious about portfolio quality and faces a 9-day wait for 1:1 mock interviews.",
        "pain_points": [
            {
                "title": "Unclear portfolio readiness for product companies",
                "category": "Placement & Career",
                "severity": "P1 - High",
                "verbatim_quote": "I don't know if my projects are good enough for product companies or if I'm just building toy notebooks.",
                "recommended_action": "Publish target-role project rubrics and real hired-learner portfolio benchmarks inside Module 3.",
            },
            {
                "title": "Long mock interview backlog with zero pre-feedback",
                "category": "Doubt Support",
                "severity": "P1 - High",
                "verbatim_quote": "I booked a 1:1 mock interview, but the earliest slot was nine days away, and I got zero automated feedback on my resume before booking.",
                "recommended_action": "Gate 1:1 mentor booking behind an instant AI resume-JD gap check and self-serve practice set.",
            },
        ],
        "feature_requests": [
            {
                "request": "AI resume-to-JD gap scanner with custom practice questions",
                "user_segment": "Career Switchers (DSML)",
                "impact_hint": "High",
                "verbatim_quote": "If the portal could scan my resume against target DSML job descriptions first and give me realistic practice questions while I wait for a mentor, that would reduce so much anxiety.",
            }
        ],
        "action_items": [
            "Launch automated resume-JD pre-check ahead of 1:1 mock interview scheduling.",
            "Add industry-grade vs. toy project rubric checklist in DSML portal.",
        ],
    },
    "INT-003": {
        "learner_persona": "B.Tech CSE Student (3rd Year) — Interview Prep",
        "overall_sentiment": "Mixed",
        "summary": "Student selected a mismatched skill track during onboarding and missed deadlines due to broken mobile table layouts and buried email alerts.",
        "pain_points": [
            {
                "title": "Ambiguous track selection during diagnostic onboarding",
                "category": "Onboarding",
                "severity": "P1 - High",
                "verbatim_quote": "I picked the wrong skill track during onboarding because the diagnostic test didn't explain the difference between Foundation and Intermediate tracks.",
                "recommended_action": "Add sample syllabus previews and a 7-day frictionless track switch option after diagnostic results.",
            },
            {
                "title": "Broken mobile dashboard and missed email reminders",
                "category": "UI/UX",
                "severity": "P1 - High",
                "verbatim_quote": "the assignment submission table cuts off horizontally on mobile Chrome. I missed a deadline because the notification email went to Promotions and there was no WhatsApp reminder.",
                "recommended_action": "Convert dashboard tables to responsive mobile cards and add opt-in WhatsApp deadline nudges.",
            },
        ],
        "feature_requests": [
            {
                "request": "WhatsApp assignment deadline reminders",
                "user_segment": "College Students",
                "impact_hint": "Medium",
                "verbatim_quote": "there was no WhatsApp reminder.",
            }
        ],
        "action_items": [
            "Fix responsive assignment table layout on mobile viewports.",
            "Add WhatsApp reminder opt-in during Week 1 onboarding.",
        ],
    },
    "INT-004": {
        "learner_persona": "Software Developer (1.5 YOE) — System Design & DSA",
        "overall_sentiment": "Negative",
        "summary": "Learner lost 90 minutes to opaque hidden test-case failures and received full spoiler code from a TA instead of guided debugging help.",
        "pain_points": [
            {
                "title": "Opaque hidden test failure wastes debugging time",
                "category": "UI/UX",
                "severity": "P1 - High",
                "verbatim_quote": "failed hidden test case 14 with just 'Wrong Answer' and no clue whether it was an integer overflow, an empty-array edge case, or a timeout. I spent 90 minutes guessing blindly.",
                "recommended_action": "Surface failure category hints (e.g., boundary condition, time limit, overflow) without exposing hidden test inputs.",
            },
            {
                "title": "TA support spoils learning with full solution paste",
                "category": "Doubt Support",
                "severity": "P1 - High",
                "verbatim_quote": "the TA just pasted the full reference solution instead of helping me debug my own code, which ruined the learning for me.",
                "recommended_action": "Enforce hint-first TA reply templates and score TA tickets on guided debugging quality.",
            },
        ],
        "feature_requests": [
            {
                "request": "Categorized failure hints on hidden test cases",
                "user_segment": "DSA & Coding Learners",
                "impact_hint": "High",
                "verbatim_quote": "no clue whether it was an integer overflow, an empty-array edge case, or a timeout.",
            }
        ],
        "action_items": [
            "Add non-spoiler failure-type tags in the online code judge.",
            "Audit TA resolution macros to require diagnostic hints before reference code.",
        ],
    },
    "INT-005": {
        "learner_persona": "Non-Tech Operations Lead (4 YOE) — Data Analytics",
        "overall_sentiment": "Negative",
        "summary": "Opaque EMI and 14-day refund terms after booking payment nearly caused an early cancellation due to perceived hidden fees.",
        "pain_points": [
            {
                "title": "Hidden EMI and refund terms trigger cancellation panic",
                "category": "Pricing",
                "severity": "P0 - Critical",
                "verbatim_quote": "The No-Cost EMI terms and the exact 14-day refund cutoff weren't shown clearly until I received the loan agreement PDF after paying the booking amount. I almost canceled on day 2 because I thought there was a hidden processing fee.",
                "recommended_action": "Display itemized No-Cost EMI schedule, zero-fee breakdown, and exact refund cutoff date pre-checkout.",
            }
        ],
        "feature_requests": [
            {
                "request": "Transparent pre-checkout EMI calculator and refund date banner",
                "user_segment": "EMI / Career Switcher Buyers",
                "impact_hint": "High",
                "verbatim_quote": "Showing a simple monthly EMI calculator and exact refund eligibility dates right on the payment page would build way more trust.",
            }
        ],
        "action_items": [
            "Redesign payment summary card with upfront EMI breakdown and refund cutoff date.",
            "Track Day-1 to Day-7 cancellation rate before and after pricing UI update.",
        ],
    },
    "INT-006": {
        "learner_persona": "Frontend Engineer (2.5 YOE) — Full-Stack Track",
        "overall_sentiment": "Positive",
        "summary": "Learner enjoys live system design debates strongly, but 10-day delays on project grading stop learners from iterating on feedback.",
        "pain_points": [
            {
                "title": "10-day project grading lag blocks iteration",
                "category": "Curriculum & Pacing",
                "severity": "P1 - High",
                "verbatim_quote": "after submitting our weekend project, we wait ten days for a generic two-line rubric score. Because feedback arrives two modules later, nobody iterates on their project.",
                "recommended_action": "Run automated LLM + linter rubric checks on GitHub submissions within minutes, reserving mentor review for architecture nuance.",
            }
        ],
        "feature_requests": [
            {
                "request": "5-minute automated GitHub PR quality & edge-case checklist",
                "user_segment": "Full-Stack Builders",
                "impact_hint": "High",
                "verbatim_quote": "Even an automated code-quality and edge-case checklist within 5 minutes of pushing to GitHub would keep people engaged.",
            }
        ],
        "action_items": [
            "Build GitHub webhook grader to give instant rubric feedback on weekend sprints.",
        ],
    },
}


def _demo_heuristic_extract(transcript: str, interview_id: str, prompt_version: str) -> TranscriptInsight:
    """Deterministic fallback extractor for arbitrary custom transcripts in Demo Mode."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", transcript) if len(s.strip()) > 20]
    pain_points: list[PainPoint] = []
    keyword_rules = [
        (["cancel", "quit", "refund", "pause", "stopping"], "P0 - Critical", "Pricing"),
        (["ta ", "mentor", "doubt", "mock", "feedback", "reply"], "P1 - High", "Doubt Support"),
        (["pacing", "behind", "recording", "module", "curriculum"], "P1 - High", "Curriculum & Pacing"),
        (["mobile", "ui", "table", "error", "wrong answer", "bug"], "P1 - High", "UI/UX"),
        (["onboarding", "diagnostic", "track", "signup"], "P1 - High", "Onboarding"),
        (["placement", "resume", "job", "interview"], "P1 - High", "Placement & Career"),
    ]

    for sent in sentences:
        low = sent.lower()
        for kws, sev, cat in keyword_rules:
            if any(k in low for k in kws):
                pain_points.append(
                    PainPoint(
                        title=f"{cat} friction noted by learner",
                        category=cat,  # type: ignore[arg-type]
                        severity=sev,  # type: ignore[arg-type]
                        verbatim_quote=sent[:240],
                        recommended_action=f"Audit {cat.lower()} workflow and add clearer in-product guidance.",
                    )
                )
                break
        if len(pain_points) >= 3:
            break

    if not pain_points and sentences:
        pain_points.append(
            PainPoint(
                title="General workflow friction in transcript",
                category="Other",
                severity="P2 - Medium",
                verbatim_quote=sentences[0][:240],
                recommended_action="Follow up with learner to clarify root cause.",
            )
        )

    return TranscriptInsight(
        interview_id=interview_id,
        learner_persona="Custom Interview Learner",
        overall_sentiment="Negative" if any(p.severity == "P0 - Critical" for p in pain_points) else "Mixed",
        summary="Deterministic Demo Mode extraction from custom transcript. Add a Groq, Gemini, or OpenAI key for full LLM synthesis.",
        pain_points=pain_points,
        feature_requests=[
            FeatureRequest(
                request="Add guided workflow improvement based on top friction",
                user_segment="Interviewed Segment",
                impact_hint="Medium",
                verbatim_quote=pain_points[0].verbatim_quote if pain_points else "",
            )
        ],
        action_items=[p.recommended_action for p in pain_points[:2]],
        prompt_version=prompt_version,
        provider="demo",
        latency_ms=18,
        fallback_used=False,
    )


def _apply_prompt_version_simulation(
    grounded_data: dict[str, Any], prompt_version: str, transcript: str
) -> dict[str, Any]:
    """
    Simulate realistic v1/v2 quality differences in Demo Mode when inspecting prompt tradeoffs
    (v1 drops grounding & loses category precision; v2 paraphrases quotes; v3 keeps exact grounding).
    """
    copy_data = json.loads(json.dumps(grounded_data))
    if prompt_version == "v1":
        for pp in copy_data["pain_points"]:
            pp["category"] = "Other"
            pp["severity"] = "P2 - Medium"
            words = pp["verbatim_quote"].split()
            pp["verbatim_quote"] = "Learner mentioned: " + " ".join(words[:10]) + "..."
        copy_data["pain_points"] = copy_data["pain_points"][:1]
    elif prompt_version == "v2":
        for pp in copy_data["pain_points"]:
            pp["verbatim_quote"] = "User stated that " + pp["verbatim_quote"][:80].lower()
    # v3 returns unmodified exact grounded quotes verified against transcript
    for pp in copy_data["pain_points"]:
        if prompt_version == "v3":
            assert pp["verbatim_quote"] in transcript
    return copy_data


def extract_insights(
    transcript: str,
    *,
    interview_id: str = "custom",
    prompt_version: str = "v3",
    provider: str = "demo",
    api_key: str = "",
) -> TranscriptInsight:
    """Run transcript through selected LLM provider (or Demo Mode) and validate schema."""
    t0 = time.perf_counter()
    if provider == "demo" or not api_key.strip():
        if interview_id in _DEMO_GROUNDED:
            raw = _apply_prompt_version_simulation(_DEMO_GROUNDED[interview_id], prompt_version, transcript)
            latency_ms = int((time.perf_counter() - t0) * 1000) + (12 if prompt_version == "v1" else 24)
            return TranscriptInsight.model_validate(
                {
                    **raw,
                    "interview_id": interview_id,
                    "prompt_version": prompt_version,
                    "provider": "demo",
                    "latency_ms": latency_ms,
                    "fallback_used": False,
                }
            )
        return _demo_heuristic_extract(transcript, interview_id, prompt_version)

    system_prompt, user_prompt = build_extraction_prompt(transcript, prompt_version)
    if provider == "groq":
        raw_text = _call_openai_compatible(
            "https://api.groq.com/openai/v1",
            "llama-3.3-70b-versatile",
            api_key.strip(),
            system_prompt,
            user_prompt,
        )
    elif provider == "openai":
        raw_text = _call_openai_compatible(
            "https://api.openai.com/v1",
            "gpt-4o-mini",
            api_key.strip(),
            system_prompt,
            user_prompt,
        )
    elif provider == "gemini":
        raw_text = _call_gemini(api_key.strip(), system_prompt, user_prompt)
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return parse_insight_json(
        raw_text,
        interview_id=interview_id,
        prompt_version=prompt_version,
        provider=provider,
        latency_ms=latency_ms,
    )
