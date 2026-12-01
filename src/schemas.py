"""Pydantic data contracts for structured user-research insight extraction."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator


CategoryType = Literal[
    "Onboarding",
    "Curriculum & Pacing",
    "Doubt Support",
    "Placement & Career",
    "UI/UX",
    "Pricing",
    "Other",
]

SeverityType = Literal["P0 - Critical", "P1 - High", "P2 - Medium"]


class PainPoint(BaseModel):
    """A single user friction point grounded in a transcript quote."""

    title: str = Field(..., min_length=3, description="Short 4-8 word summary of the issue")
    category: CategoryType = Field(..., description="Product area category")
    severity: SeverityType = Field(..., description="Urgency based on churn/blocking impact")
    verbatim_quote: str = Field(
        ...,
        min_length=5,
        description="Exact substring quote copied from the source transcript",
    )
    recommended_action: str = Field(
        ..., min_length=5, description="Concrete product or ops fix"
    )

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, v: str) -> str:
        allowed = {
            "onboarding": "Onboarding",
            "curriculum & pacing": "Curriculum & Pacing",
            "curriculum": "Curriculum & Pacing",
            "pacing": "Curriculum & Pacing",
            "doubt support": "Doubt Support",
            "mentorship": "Doubt Support",
            "placement & career": "Placement & Career",
            "placement": "Placement & Career",
            "career": "Placement & Career",
            "ui/ux": "UI/UX",
            "ux": "UI/UX",
            "pricing": "Pricing",
        }
        key = str(v or "").strip().lower()
        return allowed.get(key, "Other")

    @field_validator("severity", mode="before")
    @classmethod
    def normalize_severity(cls, v: str) -> str:
        text = str(v or "").strip().upper()
        if "P0" in text or "CRITICAL" in text or "HIGHEST" in text:
            return "P0 - Critical"
        if "P1" in text or "HIGH" in text:
            return "P1 - High"
        return "P2 - Medium"


class FeatureRequest(BaseModel):
    """A concrete feature or workflow improvement asked for by the user."""

    request: str = Field(..., min_length=3)
    user_segment: str = Field(default="General Learner")
    impact_hint: Literal["High", "Medium", "Low"] = Field(default="Medium")
    verbatim_quote: str = Field(default="")


class TranscriptInsight(BaseModel):
    """Complete structured PM synthesis extracted from one interview transcript."""

    interview_id: str = Field(default="custom")
    learner_persona: str = Field(
        ..., description="e.g., Working Professional (3 YOE, DSML)"
    )
    overall_sentiment: Literal["Positive", "Mixed", "Negative"] = Field(default="Mixed")
    summary: str = Field(..., min_length=10, description="2-3 sentence executive summary")
    pain_points: list[PainPoint] = Field(default_factory=list)
    feature_requests: list[FeatureRequest] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    prompt_version: str = Field(default="v3")
    provider: str = Field(default="demo")
    latency_ms: int = Field(default=0, ge=0)
    fallback_used: bool = Field(default=False)
