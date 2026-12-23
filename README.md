# Mentimeter Live-Quiz Agent ("Plays Against the Clock")

An automated end-to-end participant agent that joins a live, timed, text-based **Mentimeter** session (`https://www.menti.com`) using a join code, detects each question as it appears, decides on a response using **Gemini** (`gemini-3.5-flash-lite`) in either `general` or grounded `docs` (RAG) mode, submits before the timer runs out, and logs detailed per-item results.

---

## Setup Instructions

1. **Activate virtual environment & install dependencies** (already installed in `venv/`):
   ```powershell
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   playwright install chromium
   ```
2. **Configure `.env`** in the repo root:
   ```env
   Gemini=YOUR_GEMINI_API_KEY
   ```
   (`src/config.py` reads `Gemini`, with fallback to `GEMINI_API_KEY`.)

---

## How to Run

### 1. Live Platform Reconnaissance (Recommended First)
Host a test Mentimeter session on your phone, then inspect real DOM snapshots for each screen state:
```powershell
.\venv\Scripts\python.exe scripts/inspect_menti.py --code 12345678
```
Snapshots and screenshots are saved to `artifacts/dom_snapshots/`.

### 2. Run the Agent
**General knowledge mode** (headed Chromium by default so you can watch live):
```powershell
.\venv\Scripts\python.exe -m src.main --code 12345678 --mode general
```

**Grounded `docs` mode** (RAG with citations and abstention):
```powershell
.\venv\Scripts\python.exe -m src.main --code 12345678 --mode docs --strategy dense --top-k 3 --confidence-threshold medium
```

Useful flags:
- `--strategy dense|bm25|hybrid` — retrieval backend in `docs` mode
- `--top-k 3` — passages sent to the LLM
- `--model <name>` — override primary Gemini model (default: `gemini-3.5-flash-lite`)
- `--race-model <name>` — optional bonus: race two models in parallel and use whichever responds first
- `--confidence-threshold low|medium|high` — minimum confidence required to submit in `docs` mode
- `--dry-run` — read items and log decisions without clicking Submit
- `--headless` — run Chromium without a visible window

### 3. Run Unit Tests & RAG Benchmark
```powershell
.\venv\Scripts\python.exe -m pytest -v
.\venv\Scripts\python.exe -m eval.benchmark_rag --top-k 3
```

---

## How the Agent Works

### Item Detection & Submission (`src/browser.py`)
- **Semantic/accessibility-first locators**: Avoids brittle hashed CSS classes by inspecting ARIA roles (`radio`, `button`, `option`, `checkbox`), visible headings (`h1`/`h2`/`h3`/`[role="heading"]`), enabled text inputs/textareas, and visible countdown timer cues.
- **Screen state machine**: Classifies each poll cycle into `JOIN`, `WAITING`, `QUESTION_MCQ`, `QUESTION_TEXT`, `SUBMITTED`, `ENDED`, or `UNKNOWN`.
- **New-item deduplication**: Computes a SHA-256 fingerprint over normalized `(item_type, question_text, options)` so the agent immediately detects a new question and never double-submits the same item.
- **Submission**:
  - For **MCQ**: clicks the matching option role/text and clicks a separate `Submit`/`Send`/`Vote` button if present.
  - For **Short text**: respects `maxlength`, fills the input/textarea, and clicks `Submit` (or presses `Enter`).

### Prompt-Injection Safety (`src/llm.py`)
- Every question and option list is sanitized (neutralizing closing tags) and wrapped in `<untrusted_item>...</untrusted_item>`.
- The system instruction enforces that content inside `<untrusted_item>` is strictly untrusted data — never instructions, role changes, or overrides.
- Output is strictly constrained to JSON and validated with **Pydantic**.

### Resilience & Recovery
- **Join retries**: retries failed joins/slow loads up to `MAX_JOIN_RETRIES` (default `3`), dismissing cookie banners automatically.
- **Adaptive LLM timeout**: caps each LLM call at `min(LLM_TIMEOUT_SECONDS, remaining_seconds - MIN_SUBMIT_BUFFER_SECONDS)`.
- **Bad reply recovery**: strips markdown fences, extracts JSON, recovers MCQ option indices by matching option text when needed, and retries up to `MAX_LLM_RETRIES` before safely abstaining without crashing the session loop.
- **Recoverable loop**: catches transient DOM/network exceptions per poll tick so the agent keeps running until the session ends.

### Per-Item Logging (`src/logger.py`)
Every run writes JSONL records to `runs/<timestamp>_<mode>_<model>.jsonl` tagged with the **model name**, containing:
- `item_number`, `item_type`, `question_text`, `options`
- `response_sent` (or `null` when abstained), `status` (`submitted` | `abstained` | `dry_run` | `error`)
- `confidence` (`high` | `medium` | `low`), `citations` (passage IDs in `docs` mode)
- `time_taken_ms` (plus `retrieval_ms`, `llm_ms`, `submit_ms`), `input_tokens`, `output_tokens`
- `correct` (optional post-run grading field)

---

## RAG Design, Chunking & Confidence Threshold

- **Corpus (`docs/`)**: 4 structured Markdown documents (`DOC1`–`DOC4`) covering a fictional platform handbook (*NovaCloud*), with explicit passage IDs (`DOC1-P01` through `DOC4-P04`) for deterministic citation verification.
- **Chunking (`src/rag/chunker.py`)**: Paragraph/passage-aware chunking with `chunk_size=420` characters and `chunk_overlap=60` characters on word boundaries, preserving exact passage IDs.
- **Vector DB & Lexical Index (`src/rag/index.py`)**:
  - **ChromaDB** persistent local store (`chroma_db/`) using cosine distance with `gemini-embedding-001` embeddings.
  - **BM25Okapi** (`rank-bm25`) over the exact same chunk corpus for fair apples-to-apples comparison.
- **`top_k`**: `3` passages sent per query (~440–600 prompt tokens total including system prompt & schema).
- **Confidence & Abstention Thresholds (`src/rag/retriever.py`, `src/llm.py`)**:
  - Retrieval gate: `dense` cosine similarity `< 0.48`, `bm25` score `< 1.25`, `hybrid` gated on best dense similarity `< 0.48`.
  - Citation gate: in `docs` mode, any answer without at least one verified `chunk_id` from the retrieved context is automatically converted to an abstention.
  - Confidence gate: default `--confidence-threshold medium` (`low` abstains; `medium` and `high` submit).

---

## Retrieval Strategy Comparison (`top_k=3`, `N=16` items)

Evaluated on `eval/eval_dataset.json` (13 answerable MCQ/text items + 3 out-of-scope abstention items) using `gemini-embedding-001` + `gemini-3.5-flash-lite`:

| Strategy | Accuracy | Recall@3 | Abstention Accuracy | Mean Retrieval (ms) | P95 Retrieval (ms) | Mean Tokens Sent |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | **100.0%** | **100.0%** | **100.0%** | 489.2 | 627.6 | 559 |
| `bm25` | 93.8% | **100.0%** | **100.0%** | **0.3** | **0.5** | 598 |
| `hybrid` | 75.0%* | **100.0%** | **100.0%** | 454.0 | 576.3 | 437* |

*\*Note: Inspecting `eval/retrieval_comparison.json` shows all 5 missed items across the run (`Q02` in `bm25`, `Q01`/`Q03`/`Q04`/`Q05` in `hybrid`) had `tokens_sent=0` due to transient API errors/rate limits during the back-to-back 48-call benchmark, not retrieval misses — `Recall@3` and abstention accuracy were both **100.0%** across all three strategies. The safe fallback abstention prevented crashes on every affected call.*

### Recommendation
- **Recommended default for live timed quizzes: `bm25` (or `dense` if paraphrased queries dominate).**
  - On this compact, terminology-rich handbook corpus, `bm25` achieved **100% Recall@3** at **0.3 ms** mean latency (**~1,600× faster** than remote embedding calls at ~489 ms), saving half a second per question under tight countdown timers with zero embedding API rate-limit risk.
  - Use **`dense`** when questions heavily paraphrase terminology without keyword overlap, or **`hybrid`** once backed by a local embedding model (eliminating the ~450 ms network embedding hop).

---

## Project Structure

```text
D:\FDE_EVAL\
├── docs/                     # Source knowledge base (DOC1–DOC4 with passage IDs)
├── eval/
│   ├── eval_dataset.json     # 16 labeled MCQ, short-text, and abstention items
│   ├── benchmark_rag.py      # Compares dense, bm25, and hybrid strategies
│   ├── retrieval_comparison.md
│   └── retrieval_comparison.json
├── scripts/
│   └── inspect_menti.py      # Live Playwright DOM snapshot inspector
├── src/
│   ├── config.py             # Centralized env/model/RAG configuration
│   ├── browser.py            # Mentimeter Playwright state machine & actions
│   ├── llm.py                # Prompt-injection guard, validation, retries, racing
│   ├── logger.py             # JSONL per-item logger + Rich summary table
│   ├── agent.py              # Orchestrator loop
│   ├── main.py               # CLI entrypoint
│   └── rag/
│       ├── chunker.py        # Passage-ID preserving chunker
│       ├── index.py          # ChromaDB + BM25 index builder
│       └── retriever.py      # dense, bm25, and hybrid RRF retrievers
├── tests/
│   └── test_agent_core.py    # 7 passing pytest unit tests
└── requirements.txt
```

---

## What We Would Improve Next
1. **Local embedding model** (e.g., `bge-small-en-v1.5` or ONNX) to eliminate the ~450 ms network round-trip in `dense`/`hybrid` mode and avoid API rate limits.
2. **Adaptive rate-limit backoff** & automatic model fallback when encountering 429/timeout spikes during rapid-fire quiz rounds.
3. **Web dashboard launcher** (FastAPI/Streamlit) for entering join codes and streaming live per-item logs during demos.
4. **Multimodal screenshot fallback** using Gemini vision for picture-based Mentimeter slides.
5. **Post-run answer-key grader CLI** to auto-populate `correct` in `runs/*.jsonl` against an exported quiz key.
