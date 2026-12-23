"""Benchmark dense, bm25, and hybrid retrieval strategies on eval_dataset.json.

Usage:
    python -m eval.benchmark_rag
    python -m eval.benchmark_rag --top-k 3 --retrieval-only
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.config import PROJECT_ROOT, Settings
from src.llm import GeminiSolver
from src.rag.index import DocumentIndex, GeminiEmbedder
from src.rag.retriever import RetrievalStrategy, Retriever

STRATEGIES: list[RetrievalStrategy] = ["dense", "bm25", "hybrid"]


def _approx_tokens(text: str) -> int:
    # Fast ~4 chars/token estimate for comparison when LLM is skipped
    return max(1, len(text) // 4)


def _answer_matches(predicted: str | None, expected: str | None) -> bool:
    if expected is None:
        return predicted is None
    if not predicted:
        return False
    p = predicted.strip().lower()
    e = expected.strip().lower()
    return e == p or e in p or p in e


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RAG retrieval strategies.")
    parser.add_argument("--top-k", type=int, default=3, help="Passages sent to LLM")
    parser.add_argument(
        "--dataset",
        default=str(PROJECT_ROOT / "eval" / "eval_dataset.json"),
        help="Path to eval dataset JSON",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip LLM generation and measure citation recall / speed / approx tokens only",
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild ChromaDB index")
    args = parser.parse_args()

    console = Console()
    settings = Settings()
    settings.top_k = args.top_k
    settings.ensure_dirs()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    embedder = GeminiEmbedder(api_key=settings.gemini_api_key, model=settings.embedding_model)
    index = DocumentIndex.from_docs_dir(
        docs_dir=settings.docs_dir,
        chroma_dir=settings.chroma_dir,
        collection_name=settings.collection_name,
        embedder=embedder,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        rebuild=args.rebuild,
    )
    retriever = Retriever(index=index)
    solver = (
        None
        if args.retrieval_only
        else GeminiSolver(
            api_key=settings.gemini_api_key,
            primary_model=settings.primary_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.max_llm_retries,
        )
    )

    summary_rows: list[dict] = []
    detailed: dict[str, list[dict]] = {}

    for strategy in STRATEGIES:
        console.print(f"\n[bold cyan]Evaluating strategy: {strategy}[/bold cyan] (top_k={args.top_k})")
        ret_times: list[float] = []
        tok_counts: list[int] = []
        correct_count = 0
        hit_count = 0
        answerable_total = 0
        abstain_correct = 0
        abstain_total = 0
        rows: list[dict] = []

        for item in dataset:
            query = item["question"]
            if item["options"]:
                query = f"{item['question']} {' '.join(item['options'])}"

            ret = retriever.retrieve(query=query, strategy=strategy, top_k=args.top_k)
            ret_times.append(ret.retrieval_ms)
            retrieved_ids = [c.chunk_id for c in ret.chunks]
            context_str = "\n".join(f"[{c.chunk_id}] {c.text}" for c in ret.chunks)

            should_abstain = bool(item["should_abstain"])
            expected_cites = set(item.get("expected_citations", []))
            if should_abstain:
                abstain_total += 1
            else:
                answerable_total += 1
                if expected_cites and expected_cites.intersection(retrieved_ids):
                    hit_count += 1

            is_correct = False
            tokens_sent = _approx_tokens(context_str + "\n" + query)

            if solver is None:
                if should_abstain:
                    is_correct = ret.abstained_low_score
                    if is_correct:
                        abstain_correct += 1
                else:
                    is_correct = bool(expected_cites.intersection(retrieved_ids)) and not ret.abstained_low_score
                pred_text = "(abstained)" if ret.abstained_low_score else ",".join(retrieved_ids)
            else:
                if ret.abstained_low_score:
                    pred_text = None
                    is_correct = should_abstain
                    tokens_sent = 0
                    if is_correct:
                        abstain_correct += 1
                else:
                    llm_res = solver.solve(
                        item_type=item["type"],
                        question_text=item["question"],
                        options=item["options"],
                        mode="docs",
                        retrieved_chunks=ret.chunks,
                        confidence_threshold=settings.confidence_threshold,  # type: ignore[arg-type]
                    )
                    tokens_sent = llm_res.input_tokens
                    pred_text = llm_res.decision.answer_text
                    if should_abstain:
                        is_correct = llm_res.decision.abstain
                        if is_correct:
                            abstain_correct += 1
                    else:
                        is_correct = (not llm_res.decision.abstain) and _answer_matches(
                            pred_text, item["expected_answer"]
                        )

            tok_counts.append(tokens_sent)
            if is_correct:
                correct_count += 1
            rows.append(
                {
                    "id": item["id"],
                    "correct": is_correct,
                    "predicted": pred_text,
                    "expected": item["expected_answer"],
                    "retrieved_ids": retrieved_ids,
                    "retrieval_ms": ret.retrieval_ms,
                    "tokens_sent": tokens_sent,
                    "best_score": ret.best_score,
                    "abstained_low_score": ret.abstained_low_score,
                }
            )

        accuracy = (correct_count / len(dataset)) * 100.0 if dataset else 0.0
        recall = (hit_count / answerable_total) * 100.0 if answerable_total else 0.0
        abst_acc = (abstain_correct / abstain_total) * 100.0 if abstain_total else 0.0
        avg_ms = statistics.mean(ret_times) if ret_times else 0.0
        p95_ms = sorted(ret_times)[int(0.95 * (len(ret_times) - 1))] if ret_times else 0.0
        avg_tok = statistics.mean(tok_counts) if tok_counts else 0.0

        summary_rows.append(
            {
                "strategy": strategy,
                "accuracy_pct": round(accuracy, 1),
                "recall_at_k_pct": round(recall, 1),
                "abstention_acc_pct": round(abst_acc, 1),
                "mean_retrieval_ms": round(avg_ms, 2),
                "p95_retrieval_ms": round(p95_ms, 2),
                "mean_tokens_sent": round(avg_tok, 1),
            }
        )
        detailed[strategy] = rows

    # Print comparison table
    table = Table(title=f"Retrieval Strategy Comparison (top_k={args.top_k}, N={len(dataset)})")
    table.add_column("Strategy")
    table.add_column("Accuracy %", justify="right")
    table.add_column(f"Recall@{args.top_k} %", justify="right")
    table.add_column("Abstention %", justify="right")
    table.add_column("Mean ms", justify="right")
    table.add_column("P95 ms", justify="right")
    table.add_column("Mean Tokens", justify="right")

    for r in summary_rows:
        table.add_row(
            r["strategy"],
            f"{r['accuracy_pct']:.1f}%",
            f"{r['recall_at_k_pct']:.1f}%",
            f"{r['abstention_acc_pct']:.1f}%",
            f"{r['mean_retrieval_ms']:.1f}",
            f"{r['p95_retrieval_ms']:.1f}",
            f"{r['mean_tokens_sent']:.0f}",
        )
    console.print()
    console.print(table)

    # Save markdown + JSON report
    out_dir = PROJECT_ROOT / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retrieval_comparison.json").write_text(
        json.dumps({"summary": summary_rows, "details": detailed}, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        f"# Retrieval Strategy Comparison (`top_k={args.top_k}`, `N={len(dataset)}`)",
        "",
        "| Strategy | Accuracy | Recall@K | Abstention Accuracy | Mean Retrieval (ms) | P95 Retrieval (ms) | Mean Tokens Sent |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| `{r['strategy']}` | {r['accuracy_pct']:.1f}% | {r['recall_at_k_pct']:.1f}% "
            f"| {r['abstention_acc_pct']:.1f}% | {r['mean_retrieval_ms']:.1f} | {r['p95_retrieval_ms']:.1f} | {r['mean_tokens_sent']:.0f} |"
        )
    (out_dir / "retrieval_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    console.print(f"[dim]Saved comparison report to {out_dir / 'retrieval_comparison.md'}[/dim]")


if __name__ == "__main__":
    main()
