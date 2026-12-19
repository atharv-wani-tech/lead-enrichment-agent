from __future__ import annotations

import re
from urllib.parse import urljoin, urlparse

import html2text
from bs4 import BeautifulSoup, Comment

# Tags that carry no useful semantic content for lead enrichment
NOISE_TAGS = [
    "script",
    "style",
    "noscript",
    "svg",
    "canvas",
    "iframe",
    "video",
    "audio",
    "picture",
    "source",
    "form",
    "button",
    "input",
    "select",
    "textarea",
    "meta",
    "link",
    "template",
]

# Class/ID patterns typical of cookie banners, nav drawers, and boilerplate widgets
BOILERPLATE_PATTERN = re.compile(
    r"(cookie|consent|banner|modal|popup|newsletter|breadcrumb|skip-to-content|"
    r"sr-only|visually-hidden|social-share|toast|tooltip)",
    re.IGNORECASE,
)

EMAIL_REGEX = re.compile(
    r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b"
)

# Priority keywords for subpage discovery
PRIORITY_PATH_KEYWORDS: list[tuple[str, int]] = [
    ("about", 10),
    ("team", 10),
    ("leadership", 10),
    ("founders", 10),
    ("company", 9),
    ("contact", 9),
    ("pricing", 7),
    ("customers", 6),
    ("enterprise", 6),
    ("security", 5),
    ("careers", 4),
    ("blog", 2),
]

EXCLUDED_EXTENSIONS = (
    ".pdf", ".zip", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp",
    ".css", ".js", ".json", ".xml", ".ico", ".mp4", ".mp3", ".woff", ".woff2",
)


def _normalize_email(email: str) -> str:
    return email.strip().lower().rstrip(".,;:")


def _is_valid_public_email(email: str) -> bool:
    bad_suffixes = (".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp", ".css", ".js")
    if email.endswith(bad_suffixes):
        return False
    if "example.com" in email or "sentry.io" in email or "wixpress.com" in email:
        return False
    local = email.split("@", 1)[0]
    if len(local) > 40 or re.fullmatch(r"[0-9a-f]{24,}", local):
        return False
    return True


def extract_emails_and_linkedin(html: str, base_url: str) -> tuple[list[str], list[str]]:
    """Extract deterministic emails (mailto + visible text) and LinkedIn URLs before stripping DOM."""
    soup = BeautifulSoup(html, "lxml")
    emails: set[str] = set()
    linkedin_urls: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.lower().startswith("mailto:"):
            raw = href[7:].split("?")[0]
            for part in re.split(r"[,;]", raw):
                candidate = _normalize_email(part)
                if EMAIL_REGEX.fullmatch(candidate) and _is_valid_public_email(candidate):
                    emails.add(candidate)
        elif "linkedin.com/" in href.lower():
            abs_url = urljoin(base_url, href).split("?")[0].rstrip("/")
            if "/in/" in abs_url.lower() or "/company/" in abs_url.lower():
                linkedin_urls.add(abs_url)

    # Also scan visible text nodes (excluding script/style) for emails
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    visible_text = soup.get_text(separator=" ")
    for match in EMAIL_REGEX.findall(visible_text):
        candidate = _normalize_email(match)
        if _is_valid_public_email(candidate):
            emails.add(candidate)

    return sorted(emails), sorted(linkedin_urls)


def discover_relevant_links(html: str, base_url: str, max_links: int = 5) -> list[str]:
    """Score and rank internal links to find high-signal subpages."""
    soup = BeautifulSoup(html, "lxml")
    parsed_base = urlparse(base_url)
    base_host = parsed_base.netloc.lower().removeprefix("www.")

    scored: dict[str, int] = {}

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue

        abs_url = urljoin(base_url, href)
        parsed = urlparse(abs_url)
        if parsed.scheme not in ("http", "https"):
            continue

        host = parsed.netloc.lower().removeprefix("www.")
        if host != base_host:
            continue

        path = parsed.path.lower().rstrip("/")
        if not path or path == "/" or path.endswith(EXCLUDED_EXTENSIONS):
            continue

        # Skip very deep blog posts / docs articles / legal boilerplate unless explicitly targeted
        segments = [s for s in path.split("/") if s]
        if len(segments) > 2:
            continue

        link_text = a.get_text(strip=True).lower()
        clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")

        score = 0
        for keyword, weight in PRIORITY_PATH_KEYWORDS:
            if keyword in path:
                score = max(score, weight)
            elif keyword in link_text and len(link_text) < 25:
                score = max(score, weight - 1)

        if score > 0:
            # Prefer shorter paths (e.g., /about over /about/history)
            score -= max(0, len(segments) - 1) * 2
            if clean_url not in scored or score > scored[clean_url]:
                scored[clean_url] = score

    ranked = sorted(scored.items(), key=lambda item: (-item[1], len(item[0])))
    return [url for url, _ in ranked[:max_links]]


def html_to_clean_markdown(html: str, max_chars: int = 12000) -> str:
    """Strip noise tags/boilerplate and convert HTML to compact, token-efficient Markdown."""
    if not html:
        return ""

    soup = BeautifulSoup(html, "lxml")

    # Preserve title & meta description as high-signal context
    title_text = soup.title.get_text(strip=True) if soup.title else ""
    meta_desc = ""
    desc_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if desc_tag and desc_tag.get("content"):
        meta_desc = str(desc_tag["content"]).strip()

    # Remove HTML comments
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    # Remove noise tags completely
    for tag in soup.find_all(NOISE_TAGS):
        tag.decompose()

    # Remove common boilerplate widgets by class/id (collect first to avoid mutating decomposed nodes)
    to_remove = []
    for tag in soup.find_all(True):
        if tag.attrs is None or tag.name in ("html", "body", "main", "article"):
            continue
        raw_class = tag.attrs.get("class", [])
        classes = " ".join(raw_class) if isinstance(raw_class, list) else str(raw_class)
        element_id = str(tag.attrs.get("id", ""))
        if BOILERPLATE_PATTERN.search(f"{classes} {element_id}"):
            to_remove.append(tag)
    for tag in to_remove:
        if tag.attrs is not None:
            tag.decompose()

    # Strip header/nav boilerplate if a <main> or substantial body exists
    body = soup.find("main") or soup.find("body") or soup
    if body.name != "main":
        for nav_tag in body.find_all(["nav", "header"]):
            # Keep headers only if they contain an H1
            if not nav_tag.find("h1"):
                nav_tag.decompose()

    # Convert to clean Markdown
    converter = html2text.HTML2Text()
    converter.ignore_links = True
    converter.ignore_images = True
    converter.ignore_emphasis = False
    converter.body_width = 0
    converter.skip_internal_links = True

    markdown = converter.handle(str(body))

    # Deduplicate consecutive/repeated short lines & collapse blank lines
    seen_short: set[str] = set()
    cleaned_lines: list[str] = []
    for raw_line in markdown.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        if len(line) <= 2 and not line.isalnum():
            continue
        # Deduplicate repeated nav/button strings
        if len(line) < 40:
            key = line.lower()
            if key in seen_short:
                continue
            seen_short.add(key)
        cleaned_lines.append(line)

    parts: list[str] = []
    if title_text:
        parts.append(f"# Page Title: {title_text}")
    if meta_desc:
        parts.append(f"Meta Description: {meta_desc}")
    parts.extend(cleaned_lines)

    result = "\n".join(parts)
    if len(result) > max_chars:
        result = result[:max_chars].rsplit("\n", 1)[0] + "\n[...truncated for token budget...]"
    return result
