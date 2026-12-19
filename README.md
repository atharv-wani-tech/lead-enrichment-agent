# Autonomous Lead Enrichment Agent

A modular Python pipeline that takes a list of company domains, autonomously crawls their public web presence using a headless browser (**Playwright**), strips HTML noise to optimize LLM token usage, and extracts strict structured company intelligence using **Google Gemini + Pydantic**.

Built for the **SoftwareBrio AI Engineer Intern** practical assignment.

---

## Key Features

- **Automated Headless Browsing (`src/scraper.py`):** Uses async Playwright (Chromium) to render JavaScript-heavy sites (Next.js/React), blocks heavy assets (`image`, `media`, `font`) for speed, scrolls to capture lazy-loaded footers, and discovers high-signal subpages (`/about`, `/company`, `/team`, `/contact`, `/pricing`).
- **Context Pre-Processing & Token Optimization (`src/cleaner.py`):** Strips `<script>`, `<style>`, `<svg>`, `<canvas>`, forms, comments, cookie/consent banners, and repeated navigation strings before converting to compact Markdown. Logs raw HTML bytes vs. cleaned Markdown characters and `%` reduction per domain.
- **Deterministic Signal Extraction (`src/cleaner.py`):** Extracts `mailto:` links, visible public emails, and LinkedIn URLs directly from the DOM *before* stripping boilerplate so nothing is lost.
- **Strict Structured LLM Outputs (`src/extractor.py`, `src/schemas.py`):** Uses `google-genai` structured JSON output validated by Pydantic (`LLMExtractionPayload`) to guarantee:
  - `company_overview` (concise 2-sentence summary)
  - `target_audience_icp`
  - `contact_points` (public emails only)
  - `key_leadership` (names, roles, and verified LinkedIn URLs if present)
  - `data_confidence_score` (`0.0` to `1.0`)
  - `evidence_notes`
- **Fault Isolation & Resilience (`src/scraper.py`, `src/pipeline.py`):** Handles HTTP 404s, timeouts, bot blockers, missing elements, `www.` redirects, and LLM validation errors gracefully. Includes automatic `httpx` fallback if Playwright times out or fails. One failing domain never crashes the batch.
- **Bonus — Token & Cost Tracking (`src/config.py`, `src/extractor.py`):** Tracks exact input/output/total tokens and estimated USD cost per domain and across the run summary.
- **Dual Output Formats:** Exports both `output.json` (nested with summary metadata) and `output.csv` (flat CRM-ready table).

---

## Project Structure

```text
lead-enrichment-agent/
├── main.py                # CLI entry point + Rich summary table
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable template
├── output.json            # Sample structured output (postman.com, supabase.com, vapi.ai)
├── output.csv             # Sample flattened CSV output
└── src/
    ├── __init__.py
    ├── config.py          # .env loader, runtime settings, model pricing table
    ├── schemas.py         # Strict Pydantic models
    ├── cleaner.py         # HTML denoising, Markdown conversion, link scoring, email/LinkedIn extraction
    ├── scraper.py         # Async Playwright crawler + httpx fallback + bot-block detection
    ├── extractor.py       # Gemini structured extractor with retry + token/cost tracking
    └── pipeline.py        # Batch orchestrator, per-domain fault isolation, JSON/CSV writers
```

---

## Local Setup

### 1. Clone & install dependencies
```bash
git clone <your-repo-url>
cd lead-enrichment-agent

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python -m playwright install chromium
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and add your Gemini API key:
```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
MAX_SUBPAGES_PER_DOMAIN=5
PAGE_TIMEOUT_MS=20000
MAX_CHARS_PER_PAGE=12000
MAX_TOTAL_CHARS=32000
CONCURRENCY=2
```

> **Security Note:** `.env` is listed in `.gitignore`. Never commit your API key.

---

## Usage

Run on the 3 default assignment targets (`postman.com`, `supabase.com`, `vapi.ai`):
```bash
python main.py
```

Or pass custom domains and output paths:
```bash
python main.py stripe.com linear.app vercel.com --output leads.json --csv leads.csv
```

Enable verbose debug logs:
```bash
python main.py -v
```

---

## Resilience & Error Handling Design

- **404 / Missing Subpages:** Logged in the domain's `errors` array; crawling continues across remaining pages.
- **Playwright Timeouts / Crashes:** Automatically falls back to `httpx` with browser-like headers.
- **Anti-Bot / Cloudflare Challenges:** Detected via status codes and challenge markers so raw CAPTCHA pages are never passed to the LLM.
- **LLM Schema Mismatch / Transient Failure:** Retries automatically; if extraction still fails, returns `status: "partial"` with deterministically scraped contact emails intact.
- **Domain Isolation:** Every domain runs inside a `try/except` boundary so a fatal error on one domain never aborts the batch.
