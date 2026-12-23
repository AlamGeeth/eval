"""Main orchestrator loop for the live Mentimeter agent."""

from __future__ import annotations

import time
from typing import Literal

from rich.console import Console

from src.browser import MentimeterDriver, QuizItem, ScreenState
from src.config import Settings
from src.llm import GeminiSolver
from src.logger import ItemLogEntry, RunLogger
from src.rag.index import DocumentIndex, GeminiEmbedder
from src.rag.retriever import RetrievalStrategy, Retriever


class QuizAgent:
    def __init__(
        self,
        settings: Settings,
        mode: Literal["general", "docs", "auto"],
        strategy: RetrievalStrategy = "hybrid",
        dry_run: bool = False,
        max_idle_seconds: float = 180.0,
        player_name: str = "NovaAgent",
    ) -> None:
        self.settings = settings
        self.mode = mode
        self.strategy = strategy
        self.dry_run = dry_run
        self.max_idle_seconds = max_idle_seconds
        self.player_name = player_name
        self.console = Console()

        self.solver = GeminiSolver(
            api_key=settings.gemini_api_key,
            primary_model=settings.primary_model,
            race_model=settings.race_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.max_llm_retries,
        )

        self.retriever: Retriever | None = None
        if mode in ("docs", "auto"):
            self.console.print("[cyan]Loading docs knowledge base and ChromaDB index...[/cyan]")
            embedder = GeminiEmbedder(
                api_key=settings.gemini_api_key,
                model=settings.embedding_model,
            )
            index = DocumentIndex.from_docs_dir(
                docs_dir=settings.docs_dir,
                chroma_dir=settings.chroma_dir,
                collection_name=settings.collection_name,
                embedder=embedder,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            self.retriever = Retriever(index=index)
            self.console.print(
                f"[green]Indexed {len(index.chunks)} chunks from {settings.docs_dir.name}/.[/green]"
            )

        self.logger = RunLogger(
            runs_dir=settings.runs_dir,
            mode=mode,
            model_name=settings.primary_model,
            strategy=strategy if mode in ("docs", "auto") else None,
        )
        self.driver = MentimeterDriver(url=settings.menti_url, headless=settings.headless)
        self._seen_fingerprints: set[str] = set()
        self._item_number = 0
        self._last_item_graded = True

    def _process_item(self, item: QuizItem) -> None:
        self._item_number += 1
        t_start = time.perf_counter()
        retrieval_ms = 0.0
        retrieved_chunks = None
        effective_mode: Literal["general", "docs"] = (
            "docs" if self.mode in ("docs", "auto") else "general"
        )
        llm_res = None

        # Adaptive LLM timeout based on visible countdown timer
        timeout_override: float | None = None
        if item.remaining_seconds is not None:
            budget = max(2.0, item.remaining_seconds - self.settings.min_submit_buffer_seconds)
            timeout_override = min(self.settings.llm_timeout_seconds, budget)

        # Retrieve in docs or auto mode
        if self.mode in ("docs", "auto") and self.retriever is not None:
            query = item.question_text
            if item.options:
                query = f"{item.question_text} {' '.join(item.options)}"
            ret = self.retriever.retrieve(
                query=query,
                strategy=self.strategy,
                top_k=self.settings.top_k,
                min_score=self.settings.min_retrieval_score,
            )
            retrieval_ms = ret.retrieval_ms
            retrieved_chunks = ret.chunks

            if ret.abstained_low_score:
                if self.mode == "docs":
                    total_ms = (time.perf_counter() - t_start) * 1000.0
                    self.logger.record(
                        ItemLogEntry(
                            run_id=self.logger.run_id,
                            model_name=self.settings.primary_model,
                            mode="docs",
                            strategy=self.strategy,
                            item_number=self._item_number,
                            item_type=item.item_type,
                            question_text=item.question_text,
                            options=item.options,
                            response_sent=None,
                            status="abstained",
                            confidence="low",
                            citations=[],
                            time_taken_ms=round(total_ms, 2),
                            retrieval_ms=retrieval_ms,
                            reasoning_brief=f"Abstained: retrieval best_score={ret.best_score} below threshold.",
                        )
                    )
                    return
                # In auto mode, fall back to Gemini's own knowledge
                self.console.print(
                    f"[yellow]Auto mode: docs score={ret.best_score} below threshold — switching to general knowledge.[/yellow]"
                )
                effective_mode = "general"
                retrieved_chunks = None

        # Call Gemini
        llm_res = self.solver.solve(
            item_type=item.item_type,  # type: ignore[arg-type]
            question_text=item.question_text,
            options=item.options,
            mode=effective_mode,
            retrieved_chunks=retrieved_chunks,
            confidence_threshold=self.settings.confidence_threshold,  # type: ignore[arg-type]
            timeout_override=timeout_override,
        )
        decision = llm_res.decision

        # In auto mode, if docs mode abstained after reading context, retry with general knowledge
        if (
            self.mode == "auto"
            and effective_mode == "docs"
            and (decision.abstain or not decision.answer_text)
        ):
            self.console.print(
                "[yellow]Auto mode: answer not found in docs — switching to general knowledge.[/yellow]"
            )
            effective_mode = "general"
            prev_in = llm_res.input_tokens
            prev_out = llm_res.output_tokens
            prev_ms = llm_res.latency_ms
            llm_res = self.solver.solve(
                item_type=item.item_type,  # type: ignore[arg-type]
                question_text=item.question_text,
                options=item.options,
                mode="general",
                retrieved_chunks=None,
                confidence_threshold="low",
                timeout_override=timeout_override,
            )
            llm_res.input_tokens += prev_in
            llm_res.output_tokens += prev_out
            llm_res.latency_ms = round(prev_ms + llm_res.latency_ms, 2)
            decision = llm_res.decision

        if decision.abstain or not decision.answer_text:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            self.logger.record(
                ItemLogEntry(
                    run_id=self.logger.run_id,
                    model_name=llm_res.model_used,
                    mode=effective_mode,
                    strategy=self.strategy if effective_mode == "docs" else None,
                    item_number=self._item_number,
                    item_type=item.item_type,
                    question_text=item.question_text,
                    options=item.options,
                    response_sent=None,
                    status="abstained" if not llm_res.error else "error",
                    confidence=decision.confidence,
                    citations=decision.citations,
                    time_taken_ms=round(total_ms, 2),
                    retrieval_ms=retrieval_ms,
                    llm_ms=llm_res.latency_ms,
                    input_tokens=llm_res.input_tokens,
                    output_tokens=llm_res.output_tokens,
                    error=llm_res.error,
                    reasoning_brief=decision.reasoning_brief,
                )
            )
            return

        # Submit answer
        submit_ms = 0.0
        if self.dry_run:
            status = "dry_run"
        else:
            t_sub = time.perf_counter()
            if item.item_type == "mcq":
                ok = self.driver.submit_mcq(decision.answer_text)
            else:
                ok = self.driver.submit_text(decision.answer_text)
            submit_ms = round((time.perf_counter() - t_sub) * 1000.0, 2)
            status = "submitted" if ok else "error"

        total_ms = (time.perf_counter() - t_start) * 1000.0
        self.logger.record(
            ItemLogEntry(
                run_id=self.logger.run_id,
                model_name=llm_res.model_used,
                mode=effective_mode,
                strategy=self.strategy if effective_mode == "docs" else None,
                item_number=self._item_number,
                item_type=item.item_type,
                question_text=item.question_text,
                options=item.options,
                response_sent=decision.answer_text,
                status=status,
                confidence=decision.confidence,
                citations=decision.citations,
                time_taken_ms=round(total_ms, 2),
                retrieval_ms=retrieval_ms,
                llm_ms=llm_res.latency_ms,
                submit_ms=submit_ms,
                input_tokens=llm_res.input_tokens,
                output_tokens=llm_res.output_tokens,
                error=None if status != "error" else "DOM submission failed",
                reasoning_brief=decision.reasoning_brief,
            )
        )

    def run(self, join_code: str) -> None:
        self.settings.ensure_dirs()
        self.console.print(
            f"[bold cyan]Starting Mentimeter Agent[/bold cyan] | mode={self.mode} "
            f"| model={self.settings.primary_model} | strategy={self.strategy if self.mode in ('docs', 'auto') else 'n/a'}"
        )
        self.driver.start()
        try:
            self.console.print(f"Joining session code [bold]{join_code}[/bold]...")
            joined = self.driver.join_session(
                code=join_code, max_retries=self.settings.max_join_retries
            )
            if not joined:
                self.console.print(
                    "[bold red]Failed to join session after retries. Exiting cleanly.[/bold red]"
                )
                return
            self.console.print("[green]Joined session! Watching for questions... (Ctrl+C to stop)[/green]")

            last_activity = time.time()
            while True:
                try:
                    state = self.driver.detect_screen_state()
                    if state == ScreenState.ENDED:
                        self.console.print("[bold green]Session ended![/bold green]")
                        break

                    if state == ScreenState.NAME:
                        self.console.print(
                            f"[cyan]Name screen detected — entering '{self.player_name}' automatically...[/cyan]"
                        )
                        self.driver.submit_name(self.player_name)
                        last_activity = time.time()
                        continue

                    if state in (ScreenState.QUESTION_MCQ, ScreenState.QUESTION_TEXT):
                        item = self.driver.extract_item()
                        if item and item.fingerprint not in self._seen_fingerprints:
                            self._seen_fingerprints.add(item.fingerprint)
                            last_activity = time.time()
                            self.console.print(
                                f"\n[bold]New {item.item_type.upper()} detected:[/bold] {item.question_text}"
                            )
                            self._process_item(item)
                            self._last_item_graded = False
                    elif not self._last_item_graded and state in (
                        ScreenState.WAITING,
                        ScreenState.SUBMITTED,
                        ScreenState.UNKNOWN,
                    ):
                        feedback = self.driver.detect_feedback_result()
                        if feedback is not None:
                            self.logger.update_last_correct(feedback)
                            self._last_item_graded = True
                            last_activity = time.time()

                    if time.time() - last_activity > self.max_idle_seconds:
                        self.console.print(
                            f"[yellow]No new questions for {self.max_idle_seconds:.0f}s. Finishing run.[/yellow]"
                        )
                        break

                    time.sleep(self.settings.poll_interval_seconds)
                except KeyboardInterrupt:
                    self.console.print("\n[yellow]Stopped by user.[/yellow]")
                    break
                except Exception as exc:
                    # Never stop the run on a transient DOM/network error
                    self.console.print(f"[red]Recoverable loop error:[/red] {exc}")
                    time.sleep(1.0)
        finally:
            self.driver.close()
            self.logger.print_summary()
