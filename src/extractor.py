from __future__ import annotations

import logging
from typing import Optional

from google import genai
from google.genai import types
from pydantic import ValidationError

from src.config import Settings, estimate_cost_usd
from src.schemas import LLMExtractionPayload, TokenUsage

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """You are an expert B2B Lead Enrichment Analyst.
Your job is to extract accurate, grounded company intelligence strictly from the provided cleaned web content.

Rules:
1. NEVER hallucinate facts, emails, names, titles, or LinkedIn URLs.
2. `company_overview`: Exactly 2 concise, clear sentences explaining what the company does and its main product.
3. `target_audience_icp`: Clearly describe who the product is built for (e.g., "Developers building backend applications and engineering teams scaling Postgres databases").
4. `contact_points`: Include only real public/generic email addresses explicitly present in the content or deterministic signals (e.g., contact@, sales@, support@, press@, security@).
5. `key_leadership`: Include only named founders, CEOs, CTOs, executives, or leadership team members explicitly mentioned on the pages. Attach a LinkedIn URL ONLY if it explicitly appears in the content for that person.
6. `data_confidence_score`: Float between 0.0 and 1.0:
   - 0.9–1.0: Complete overview, ICP, contact email(s), and verified leadership.
   - 0.7–0.89: Strong overview & ICP, missing either leadership or public email.
   - 0.4–0.69: Partial info (e.g., only homepage crawled or limited text).
   - 0.0–0.39: Very thin/blocked content.
7. `evidence_notes`: Briefly note which pages contributed key facts and what (if anything) was not publicly available on the crawled pages.
"""


class GeminiExtractor:
    """Structured LLM extraction using Google Gemini and strict Pydantic schemas."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def extract(
        self,
        domain: str,
        cleaned_context: str,
        pages_crawled: list[str],
    ) -> tuple[Optional[LLMExtractionPayload], TokenUsage, Optional[str]]:
        """Run structured extraction and return (payload, token_usage, error_message)."""
        prompt = (
            f"Target Company Domain: {domain}\n"
            f"Pages Successfully Crawled ({len(pages_crawled)}): {', '.join(pages_crawled)}\n\n"
            f"Cleaned Web Content:\n{cleaned_context}"
        )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=LLMExtractionPayload,
            temperature=0.1,
        )

        last_error: Optional[str] = None
        for attempt in range(1, 3):
            try:
                response = self.client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=prompt,
                    config=config,
                )

                usage_meta = getattr(response, "usage_metadata", None)
                input_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
                output_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
                total_tokens = int(getattr(usage_meta, "total_token_count", input_tokens + output_tokens) or 0)
                token_usage = TokenUsage(
                    model=self.settings.gemini_model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    estimated_cost_usd=estimate_cost_usd(
                        self.settings.gemini_model, input_tokens, output_tokens
                    ),
                )

                raw_text = response.text or ""
                if not raw_text.strip():
                    last_error = f"Attempt {attempt}: Empty response from Gemini"
                    continue

                payload = LLMExtractionPayload.model_validate_json(raw_text)
                return payload, token_usage, None

            except ValidationError as exc:
                last_error = f"Attempt {attempt}: Pydantic validation error ({exc})"
                logger.warning("Validation error for %s: %s", domain, exc)
            except Exception as exc:
                last_error = f"Attempt {attempt}: LLM API error ({type(exc).__name__}: {exc})"
                logger.warning("LLM error for %s (attempt %d): %s", domain, attempt, exc)

        empty_usage = TokenUsage(model=self.settings.gemini_model)
        return None, empty_usage, last_error or "Unknown extraction failure"
