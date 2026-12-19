from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Approximate USD pricing per 1M tokens for cost tracking
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    gemini_api_key: str
    gemini_model: str = "gemini-3.5-flash-lite"
    max_subpages_per_domain: int = 5
    page_timeout_ms: int = 20000
    max_chars_per_page: int = 12000
    max_total_chars: int = 32000
    concurrency: int = 2
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )


def load_settings() -> Settings:
    """Load and validate configuration from environment / .env file."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    return Settings(
        gemini_api_key=api_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        max_subpages_per_domain=int(os.getenv("MAX_SUBPAGES_PER_DOMAIN", "5")),
        page_timeout_ms=int(os.getenv("PAGE_TIMEOUT_MS", "20000")),
        max_chars_per_page=int(os.getenv("MAX_CHARS_PER_PAGE", "12000")),
        max_total_chars=int(os.getenv("MAX_TOTAL_CHARS", "32000")),
        concurrency=int(os.getenv("CONCURRENCY", "2")),
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate API cost in USD from token counts."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    cost = (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate
    return round(cost, 6)
