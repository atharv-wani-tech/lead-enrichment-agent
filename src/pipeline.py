from __future__ import annotations

import asyncio
import csv
import json
import logging
import time
from pathlib import Path

from playwright.async_api import async_playwright

from src.config import Settings
from src.extractor import GeminiExtractor
from src.schemas import CompanyIntelligence
from src.scraper import crawl_domain

logger = logging.getLogger(__name__)


async def enrich_domains(
    domains: list[str],
    settings: Settings,
) -> list[CompanyIntelligence]:
    """Run the full autonomous enrichment pipeline across a list of domains."""
    extractor = GeminiExtractor(settings)
    results: list[CompanyIntelligence] = []
    sem = asyncio.Semaphore(max(1, settings.concurrency))

    async with async_playwright() as p:
        browser = None
        launch_args = [
            "--disable-blink-features=AutomationControlled",
            "--no-sandbox",
            "--disable-dev-shm-usage",
        ]
        for launch_kwargs in (
            {"headless": True, "args": launch_args},
            {"headless": True, "channel": "chrome", "args": launch_args},
            {"headless": True, "channel": "msedge", "args": launch_args},
        ):
            try:
                browser = await p.chromium.launch(**launch_kwargs)
                label = launch_kwargs.get("channel", "bundled-chromium")
                logger.info("Playwright browser launched using %s", label)
                break
            except Exception as exc:
                logger.debug("Playwright launch failed for %s: %s", launch_kwargs.get("channel", "bundled"), exc)
        if browser is None:
            logger.warning("Could not launch Chromium/Chrome/Edge; falling back to httpx-only mode.")

        async def _process_one(domain: str) -> CompanyIntelligence:
            async with sem:
                started = time.perf_counter()
                try:
                    crawl = await crawl_domain(browser, domain, settings)
                    pages_crawled = [pg.url for pg in crawl.pages]

                    if not crawl.pages:
                        return CompanyIntelligence(
                            domain=crawl.domain,
                            status="failed",
                            pages_crawled=[],
                            elapsed_seconds=round(time.perf_counter() - started, 2),
                            errors=crawl.errors or ["No pages could be fetched."],
                        )

                    # Compute token/character reduction compared to raw HTML
                    raw_bytes = crawl.raw_html_bytes
                    cleaned_chars = crawl.cleaned_markdown_chars
                    reduction_pct = (
                        round((1.0 - (cleaned_chars / raw_bytes)) * 100, 1)
                        if raw_bytes > 0
                        else 0.0
                    )

                    context = crawl.build_llm_context(max_total_chars=settings.max_total_chars)
                    payload, token_usage, llm_err = await asyncio.to_thread(
                        extractor.extract, crawl.domain, context, pages_crawled
                    )

                    errors = list(crawl.errors)
                    if llm_err:
                        errors.append(llm_err)

                    if payload is None:
                        return CompanyIntelligence(
                            domain=crawl.domain,
                            status="partial",
                            contact_points=crawl.emails,
                            data_confidence_score=0.1,
                            pages_crawled=pages_crawled,
                            raw_html_bytes=raw_bytes,
                            cleaned_markdown_chars=cleaned_chars,
                            token_reduction_pct=max(0.0, reduction_pct),
                            token_usage=token_usage,
                            elapsed_seconds=round(time.perf_counter() - started, 2),
                            errors=errors,
                            evidence_notes="Crawl succeeded, but structured LLM extraction failed.",
                        )

                    # Merge deterministic emails so none are accidentally dropped
                    merged_emails = sorted(
                        {e.strip().lower() for e in (*crawl.emails, *payload.contact_points) if e.strip()}
                    )

                    status = "success" if len(pages_crawled) >= 2 or not llm_err else "partial"
                    return CompanyIntelligence(
                        domain=crawl.domain,
                        status=status,
                        company_overview=payload.company_overview,
                        target_audience_icp=payload.target_audience_icp,
                        contact_points=merged_emails,
                        key_leadership=payload.key_leadership,
                        data_confidence_score=payload.data_confidence_score,
                        pages_crawled=pages_crawled,
                        raw_html_bytes=raw_bytes,
                        cleaned_markdown_chars=cleaned_chars,
                        token_reduction_pct=max(0.0, reduction_pct),
                        token_usage=token_usage,
                        elapsed_seconds=round(time.perf_counter() - started, 2),
                        errors=errors,
                        evidence_notes=payload.evidence_notes,
                    )

                except Exception as exc:
                    logger.exception("Unhandled error enriching %s", domain)
                    return CompanyIntelligence(
                        domain=domain,
                        status="failed",
                        elapsed_seconds=round(time.perf_counter() - started, 2),
                        errors=[f"Unhandled pipeline error: {type(exc).__name__}: {exc}"],
                    )

        try:
            tasks = [_process_one(d) for d in domains]
            results = await asyncio.gather(*tasks)
        finally:
            if browser is not None:
                await browser.close()

    return list(results)


def save_json(results: list[CompanyIntelligence], output_path: Path) -> None:
    """Save enriched records as formatted JSON with run summary metadata."""
    total_input = sum(r.token_usage.input_tokens for r in results if r.token_usage)
    total_output = sum(r.token_usage.output_tokens for r in results if r.token_usage)
    total_cost = round(
        sum(r.token_usage.estimated_cost_usd for r in results if r.token_usage), 6
    )

    payload = {
        "summary": {
            "total_domains": len(results),
            "succeeded": sum(1 for r in results if r.status == "success"),
            "partial": sum(1 for r in results if r.status == "partial"),
            "failed": sum(1 for r in results if r.status == "failed"),
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_estimated_cost_usd": total_cost,
        },
        "results": [r.model_dump() for r in results],
    }

    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_csv(results: list[CompanyIntelligence], output_path: Path) -> None:
    """Save flattened enriched records as CSV for spreadsheet/CRM import."""
    fieldnames = [
        "domain",
        "status",
        "company_overview",
        "target_audience_icp",
        "contact_points",
        "key_leadership",
        "data_confidence_score",
        "pages_crawled",
        "token_reduction_pct",
        "total_tokens",
        "estimated_cost_usd",
        "elapsed_seconds",
        "errors",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            leaders = "; ".join(
                f"{m.name} ({m.role})" + (f" [{m.linkedin_url}]" if m.linkedin_url else "")
                for m in r.key_leadership
            )
            writer.writerow(
                {
                    "domain": r.domain,
                    "status": r.status,
                    "company_overview": r.company_overview,
                    "target_audience_icp": r.target_audience_icp,
                    "contact_points": "; ".join(r.contact_points),
                    "key_leadership": leaders,
                    "data_confidence_score": r.data_confidence_score,
                    "pages_crawled": "; ".join(r.pages_crawled),
                    "token_reduction_pct": r.token_reduction_pct,
                    "total_tokens": r.token_usage.total_tokens if r.token_usage else 0,
                    "estimated_cost_usd": r.token_usage.estimated_cost_usd if r.token_usage else 0.0,
                    "elapsed_seconds": r.elapsed_seconds,
                    "errors": "; ".join(r.errors),
                }
            )
