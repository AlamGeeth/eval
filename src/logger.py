"""Per-item run logger (JSONL persistence + Rich terminal summary table)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table


@dataclass
class ItemLogEntry:
    run_id: str
    model_name: str
    mode: str
    strategy: str | None
    item_number: int
    item_type: str
    question_text: str
    options: list[str]
    response_sent: str | None
    status: str  # "submitted" | "abstained" | "error" | "dry_run"
    confidence: str
    citations: list[str] = field(default_factory=list)
    time_taken_ms: float = 0.0
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    submit_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    correct: bool | None = None
    error: str | None = None
    reasoning_brief: str = ""
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RunLogger:
    def __init__(
        self,
        runs_dir: Path,
        mode: str,
        model_name: str,
        strategy: str | None = None,
    ) -> None:
        runs_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_model = "".join(c if c.isalnum() or c in "-_." else "_" for c in model_name)
        self.run_id = f"{ts}_{mode}_{safe_model}"
        self.model_name = model_name
        self.mode = mode
        self.strategy = strategy
        self.log_path = runs_dir / f"{self.run_id}.jsonl"
        self.entries: list[ItemLogEntry] = []
        self.console = Console()
        self.started_at = time.time()

    def record(self, entry: ItemLogEntry) -> None:
        self.entries.append(entry)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

        status_color = {
            "submitted": "green",
            "abstained": "yellow",
            "dry_run": "cyan",
            "error": "red",
        }.get(entry.status, "white")

        cites = f" | cites={','.join(entry.citations)}" if entry.citations else ""
        self.console.print(
            f"[bold]Item {entry.item_number}[/bold] ({entry.item_type}, mode={entry.mode}) "
            f"[{status_color}]{entry.status.upper()}[/{status_color}] "
            f"resp={entry.response_sent!r} conf={entry.confidence} "
            f"time={entry.time_taken_ms:.0f}ms{cites}"
        )

    def update_last_correct(self, is_correct: bool) -> None:
        """Attach Mentimeter's live Correct/Incorrect feedback to the last logged item."""
        if not self.entries:
            return
        last = self.entries[-1]
        if last.correct is not None:
            return
        last.correct = is_correct
        # Rewrite JSONL so persisted file matches the summary table exactly
        with self.log_path.open("w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        color = "green" if is_correct else "red"
        label = "CORRECT" if is_correct else "INCORRECT"
        self.console.print(f"  [dim]Item {last.item_number} graded:[/dim] [{color}]{label}[/{color}]")

    def print_summary(self) -> None:
        table = Table(title=f"Run Summary — {self.run_id} (model={self.model_name})")
        table.add_column("#", justify="right")
        table.add_column("Type")
        table.add_column("Mode")
        table.add_column("Response Sent", max_width=32)
        table.add_column("Status")
        table.add_column("Conf")
        table.add_column("Time (ms)", justify="right")
        table.add_column("Tokens (in/out)", justify="right")
        table.add_column("Citations")
        table.add_column("Correct")

        for e in self.entries:
            corr = "-" if e.correct is None else ("yes" if e.correct else "no")
            table.add_row(
                str(e.item_number),
                e.item_type,
                e.mode,
                e.response_sent or "(abstained)",
                e.status,
                e.confidence,
                f"{e.time_taken_ms:.0f}",
                f"{e.input_tokens}/{e.output_tokens}",
                ",".join(e.citations) or "-",
                corr,
            )

        self.console.print()
        self.console.print(table)
        self.console.print(f"[dim]Saved run log to: {self.log_path}[/dim]")
