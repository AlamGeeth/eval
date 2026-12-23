"""CLI entrypoint for the Mentimeter live-quiz agent."""

from __future__ import annotations

import argparse

from src.agent import QuizAgent
from src.config import Settings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Automated Mentimeter live-quiz agent (general & docs RAG modes)."
    )
    p.add_argument("--code", required=True, help="Mentimeter join code (e.g. 12345678)")
    p.add_argument(
        "--mode",
        choices=["general", "docs", "auto"],
        default="general",
        help="Answering mode: general knowledge, strict grounded docs RAG, or auto (docs first, fallback to general)",
    )
    p.add_argument(
        "--strategy",
        choices=["dense", "bm25", "hybrid"],
        default="hybrid",
        help="Retrieval strategy for docs mode (default: hybrid)",
    )
    p.add_argument("--top-k", type=int, default=3, help="Number of passages sent to LLM")
    p.add_argument("--model", default=None, help="Override primary Gemini model name")
    p.add_argument("--race-model", default=None, help="Optional second model to race")
    p.add_argument(
        "--confidence-threshold",
        choices=["low", "medium", "high"],
        default="medium",
        help="Minimum confidence required to submit in docs mode",
    )
    p.add_argument("--headless", action="store_true", help="Run Chromium in headless mode")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Read items and decide answers, but do not click Submit",
    )
    p.add_argument(
        "--name",
        default="NovaAgent",
        help="Participant display name for Mentimeter's name screen",
    )
    p.add_argument(
        "--max-idle",
        type=float,
        default=180.0,
        help="Stop after N seconds with no new items",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    settings = Settings()
    settings.top_k = args.top_k
    settings.retrieval_strategy = args.strategy
    settings.confidence_threshold = args.confidence_threshold
    settings.headless = args.headless
    if args.model:
        settings.primary_model = args.model
    if args.race_model:
        settings.race_model = args.race_model

    agent = QuizAgent(
        settings=settings,
        mode=args.mode,
        strategy=args.strategy,
        dry_run=args.dry_run,
        max_idle_seconds=args.max_idle,
        player_name=args.name,
    )
    agent.run(join_code=args.code)


if __name__ == "__main__":
    main()
