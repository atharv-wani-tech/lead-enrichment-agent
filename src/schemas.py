from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class LeadershipMember(BaseModel):
    """A key leadership or team member extracted from public pages."""

    name: str = Field(..., description="Full name of the person.")
    role: str = Field(..., description="Role, job title, or relationship to the company.")
    linkedin_url: Optional[str] = Field(
        default=None,
        description="Public LinkedIn profile URL if explicitly found in the content, otherwise null.",
    )


class LLMExtractionPayload(BaseModel):
    """Strict structured schema returned by the LLM."""

    company_overview: str = Field(
        ...,
        description="A concise 2-sentence summary describing what the company does and its core product.",
    )
    target_audience_icp: str = Field(
        ...,
        description="Ideal Customer Profile (ICP): who the product is built for (e.g., 'Developers building backend applications').",
    )
    contact_points: list[str] = Field(
        default_factory=list,
        description="Public or generic email addresses found on the site (e.g., contact@, sales@, support@). Do not invent emails.",
    )
    key_leadership: list[LeadershipMember] = Field(
        default_factory=list,
        description="Named founders, executives, or leadership team members explicitly mentioned on the site.",
    )
    data_confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Estimated score between 0.0 and 1.0 reflecting completeness and reliability of extracted data.",
    )
    evidence_notes: Optional[str] = Field(
        default=None,
        description="Brief note explaining what sources supported the extraction or what was missing.",
    )


class TokenUsage(BaseModel):
    """Token consumption and estimated API cost for a single domain run."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class CompanyIntelligence(BaseModel):
    """Final enriched lead record exported to JSON/CSV."""

    domain: str
    status: str = Field(
        ...,
        description="One of: 'success', 'partial', 'failed'.",
    )
    company_overview: str = ""
    target_audience_icp: str = ""
    contact_points: list[str] = Field(default_factory=list)
    key_leadership: list[LeadershipMember] = Field(default_factory=list)
    data_confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    pages_crawled: list[str] = Field(default_factory=list)
    raw_html_bytes: int = 0
    cleaned_markdown_chars: int = 0
    token_reduction_pct: float = 0.0
    token_usage: Optional[TokenUsage] = None
    elapsed_seconds: float = 0.0
    errors: list[str] = Field(default_factory=list)
    evidence_notes: Optional[str] = None
