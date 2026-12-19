from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx
from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)

from src.cleaner import (
    discover_relevant_links,
    extract_emails_and_linkedin,
    html_to_clean_markdown,
)
from src.config import Settings

logger = logging.getLogger(__name__)

# Common candidate paths to probe if homepage navigation hides links in JS menus
FALLBACK_PATHS = ["/about", "/company", "/team", "/contact", "/pricing"]

BOT_BLOCK_MARKERS = (
    "cf-browser-verification",
    "attention required! | cloudflare",
    "just a moment...",
    "verify you are human",
    "access denied",
    "enable javascript and cookies to continue",
)


@dataclass
class CrawledPage:
    url: str
    raw_html_bytes: int
    markdown: str
    emails: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)


@dataclass
class DomainCrawlResult:
    domain: str
    base_url: str
    pages: list[CrawledPage] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)
    raw_html_bytes: int = 0
    cleaned_markdown_chars: int = 0
    errors: list[str] = field(default_factory=list)

    def build_llm_context(self, max_total_chars: int = 32000) -> str:
        """Assemble clean Markdown context from crawled pages within token budget."""
        sections: list[str] = []
        total_len = 0

        for page in self.pages:
            header = f"\n\n=== SOURCE: {page.url} ===\n"
            chunk = header + page.markdown
            if total_len + len(chunk) > max_total_chars:
                remaining = max_total_chars - total_len - len(header)
                if remaining > 400:
                    sections.append(header + page.markdown[:remaining] + "\n[...truncated...]")
                break
            sections.append(chunk)
            total_len += len(chunk)

        signals: list[str] = []
        if self.emails:
            signals.append(f"Deterministic Emails Found: {', '.join(self.emails)}")
        if self.linkedin_urls:
            signals.append(f"Deterministic LinkedIn URLs Found: {', '.join(self.linkedin_urls)}")

        signal_block = "\n".join(signals)
        if signal_block:
            return f"{signal_block}\n" + "".join(sections)
        return "".join(sections).strip()


def normalize_domain(domain: str) -> tuple[str, str]:
    """Return (clean_domain, https_url) from user input."""
    raw = domain.strip()
    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        host = parsed.netloc.lower().removeprefix("www.")
        return host, f"{parsed.scheme}://{parsed.netloc}"
    clean = raw.lower().removeprefix("www.").strip("/")
    return clean, f"https://{clean}"


def _is_bot_blocked(html: str, status_code: int | None) -> bool:
    if status_code in (403, 429, 503):
        snippet = html[:3000].lower()
        return any(marker in snippet for marker in BOT_BLOCK_MARKERS) or len(html) < 2500
    snippet = html[:2000].lower()
    return any(marker in snippet for marker in BOT_BLOCK_MARKERS)


async def _fetch_with_httpx(url: str, settings: Settings) -> tuple[str, int | None]:
    """Lightweight HTTP fallback when Playwright fails or hits a transient block."""
    headers = {
        "User-Agent": settings.user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=settings.page_timeout_ms / 1000,
        headers=headers,
    ) as client:
        resp = await client.get(url)
        return resp.text, resp.status_code


async def _fetch_page_playwright(
    context: BrowserContext,
    url: str,
    settings: Settings,
) -> tuple[str, int | None]:
    """Render a JS-heavy page with Playwright, blocking heavy media for speed."""
    page: Page = await context.new_page()
    try:
        # Abort images, fonts, and media to drastically speed up crawling
        async def _route_handler(route):
            if route.request.resource_type in ("image", "media", "font"):
                await route.abort()
            else:
                await route.continue_()

        await page.route("**/*", _route_handler)

        response = await page.goto(
            url,
            wait_until="domcontentloaded",
            timeout=settings.page_timeout_ms,
        )
        # Allow dynamic JS frameworks (Next.js/React) a brief moment to hydrate
        try:
            await page.wait_for_load_state("networkidle", timeout=5000)
        except PlaywrightTimeoutError:
            await page.wait_for_timeout(1200)

        # Gentle scroll to trigger lazy-loaded footer links & contact emails
        try:
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight * 0.7)")
            await page.wait_for_timeout(400)
        except Exception:
            pass

        html = await page.content()
        status_code = response.status if response else None
        return html, status_code
    finally:
        await page.close()


async def _safe_fetch_page(
    context: BrowserContext | None,
    url: str,
    settings: Settings,
) -> tuple[str | None, str | None]:
    """Fetch a single URL with Playwright + httpx fallback and resilient error messages."""
    html: str = ""
    status_code: int | None = None

    if context is not None:
        try:
            html, status_code = await _fetch_page_playwright(context, url, settings)
            if status_code == 404:
                return None, f"{url}: HTTP 404 Not Found"
            if html and not _is_bot_blocked(html, status_code):
                return html, None
            logger.warning("Playwright received potential block/thin page (%s) for %s", status_code, url)
        except PlaywrightTimeoutError:
            logger.warning("Playwright timeout on %s; trying httpx fallback", url)
        except Exception as exc:
            logger.warning("Playwright error on %s (%s); trying httpx fallback", url, exc)

    # Fallback to httpx
    try:
        fb_html, fb_status = await _fetch_with_httpx(url, settings)
        if fb_status == 404:
            return None, f"{url}: HTTP 404 Not Found"
        if fb_html and not _is_bot_blocked(fb_html, fb_status):
            return fb_html, None
        return None, f"{url}: Blocked or unavailable (HTTP {fb_status})"
    except Exception as exc:
        return None, f"{url}: Fetch failed ({type(exc).__name__}: {exc})"


async def crawl_domain(
    browser: Browser | None,
    raw_domain: str,
    settings: Settings,
) -> DomainCrawlResult:
    """Autonomously crawl a company's homepage and high-value subpages."""
    domain, base_url = normalize_domain(raw_domain)
    result = DomainCrawlResult(domain=domain, base_url=base_url)
    all_emails: set[str] = set()
    all_linkedin: set[str] = set()

    context: BrowserContext | None = None
    if browser is not None:
        context = await browser.new_context(
            user_agent=settings.user_agent,
            viewport={"width": 1280, "height": 800},
            ignore_https_errors=True,
        )

    try:
        # 1. Fetch homepage
        homepage_html, err = await _safe_fetch_page(context, base_url, settings)
        if not homepage_html:
            result.errors.append(err or f"{base_url}: Homepage unavailable")
            # Try www. fallback if bare domain failed
            www_url = f"https://www.{domain}"
            homepage_html, err2 = await _safe_fetch_page(context, www_url, settings)
            if not homepage_html:
                result.errors.append(err2 or f"{www_url}: Fallback unavailable")
                return result
            result.base_url = www_url

        emails, linkedin_urls = extract_emails_and_linkedin(homepage_html, result.base_url)
        all_emails.update(emails)
        all_linkedin.update(linkedin_urls)

        md = html_to_clean_markdown(homepage_html, max_chars=settings.max_chars_per_page)
        result.pages.append(
            CrawledPage(
                url=result.base_url,
                raw_html_bytes=len(homepage_html.encode("utf-8", errors="ignore")),
                markdown=md,
                emails=emails,
                linkedin_urls=linkedin_urls,
            )
        )

        # 2. Discover high-signal subpages from homepage links
        discovered = discover_relevant_links(
            homepage_html,
            result.base_url,
            max_links=settings.max_subpages_per_domain,
        )

        # Ensure key fallback paths are considered if fewer than max_subpages found
        seen_urls = {result.base_url.rstrip("/")} | {u.rstrip("/") for u in discovered}
        if len(discovered) < settings.max_subpages_per_domain:
            for path in FALLBACK_PATHS:
                candidate = f"{result.base_url.rstrip('/')}{path}"
                if candidate not in seen_urls:
                    discovered.append(candidate)
                    seen_urls.add(candidate)
                if len(discovered) >= settings.max_subpages_per_domain:
                    break

        # 3. Fetch discovered subpages concurrently (small semaphore per domain)
        sem = asyncio.Semaphore(3)

        async def _crawl_subpage(url: str) -> None:
            async with sem:
                sub_html, sub_err = await _safe_fetch_page(context, url, settings)
                if not sub_html:
                    if sub_err:
                        result.errors.append(sub_err)
                    return

                sub_emails, sub_li = extract_emails_and_linkedin(sub_html, url)
                sub_md = html_to_clean_markdown(sub_html, max_chars=settings.max_chars_per_page)
                if len(sub_md) < 80:
                    return

                all_emails.update(sub_emails)
                all_linkedin.update(sub_li)
                result.pages.append(
                    CrawledPage(
                        url=url,
                        raw_html_bytes=len(sub_html.encode("utf-8", errors="ignore")),
                        markdown=sub_md,
                        emails=sub_emails,
                        linkedin_urls=sub_li,
                    )
                )

        await asyncio.gather(*(_crawl_subpage(url) for url in discovered))

        result.emails = sorted(all_emails)
        result.linkedin_urls = sorted(all_linkedin)
        result.raw_html_bytes = sum(p.raw_html_bytes for p in result.pages)
        result.cleaned_markdown_chars = sum(len(p.markdown) for p in result.pages)
        return result
    finally:
        if context is not None:
            await context.close()
