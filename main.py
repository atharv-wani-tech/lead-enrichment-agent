from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.config import load_settings
from src.pipeline import enrich_domains, save_csv, save_json

DEFAULT_DOMAINS = [
    "postman.com",
    "supabase.com",
    "vapi.ai",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Lead Enrichment Agent using Playwright + Gemini Structured Outputs."
    )
    parser.add_argument(
        "domains",
        nargs="*",
        help="Target company domains (defaults to postman.com supabase.com vapi.ai).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="output.json",
        help="Path to write JSON output (default: output.json).",
    )
    parser.add_argument(
        "--csv",
        default="output.csv",
        help="Optional path to write flattened CSV output (default: output.csv).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    console = Console()
    domains = args.domains if args.domains else DEFAULT_DOMAINS

    try:
        settings = load_settings()
    except ValueError as exc:
        console.print(f"[bold red]Configuration error:[/bold red] {exc}")
        return 1

    console.print(
        f"[bold cyan]Autonomous Lead Enrichment Agent[/bold cyan] | "
        f"Model: [green]{settings.gemini_model}[/green] | "
        f"Domains: [yellow]{', '.join(domains)}[/yellow]\n"
    )

    results = asyncio.run(enrich_domains(domains, settings))

    json_path = Path(args.output)
    save_json(results, json_path)
    if args.csv:
        csv_path = Path(args.csv)
        save_csv(results, csv_path)

    table = Table(title="Enrichment Summary")
    table.add_column("Domain", style="cyan", no_wrap=True)
    table.add_column("Status", style="green")
    table.add_column("Pages", justify="right")
    table.add_column("HTML→MD Saved", justify="right")
    table.add_column("Confidence", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Est. Cost", justify="right")
    table.add_column("Time", justify="right")

    for r in results:
        status_style = (
            "[green]success[/green]"
            if r.status == "success"
            else "[yellow]partial[/yellow]"
            if r.status == "partial"
            else "[red]failed[/red]"
        )
        tokens = r.token_usage.total_tokens if r.token_usage else 0
        cost = r.token_usage.estimated_cost_usd if r.token_usage else 0.0
        table.add_row(
            r.domain,
            status_style,
            str(len(r.pages_crawled)),
            f"{r.token_reduction_pct:.1f}%",
            f"{r.data_confidence_score:.2f}",
            f"{tokens:,}",
            f"${cost:.5f}",
            f"{r.elapsed_seconds:.1f}s",
        )

    console.print(table)
    console.print(f"\n[bold green]Saved:[/bold green] {json_path.resolve()}")
    if args.csv:
        console.print(f"[bold green]Saved:[/bold green] {Path(args.csv).resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
