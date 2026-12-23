# Mentimeter Live-Quiz Agent — Demo Guide & Codebase Map

One-page cheat sheet with the exact commands to run, everything we built and verified live, and what every file in `D:\FDE_EVAL` does.

---

## 1. Exact Run Commands

### The 2 Main Commands (Side-by-Side 2-Agent Demo)

Open two PowerShell windows in `D:\FDE_EVAL` and run one in each:

**Terminal 1 — Grounded RAG Agent (`NovaDocs`):**
```powershell
.\venv\Scripts\python.exe -m src.main --code <JOIN_CODE> --mode docs --strategy bm25 --top-k 3 --name NovaDocs
```

**Terminal 2 — General Knowledge Agent (`NovaGeneral`):**
```powershell
.\venv\Scripts\python.exe -m src.main --code <JOIN_CODE> --mode general --name NovaGeneral
```

*(Pace slides ~12–15 seconds apart on your phone so combined traffic stays comfortably under Gemini free-tier `15 RPM`.)*

---

### Other Useful Commands

**Single agent that switches automatically between `docs` and `general`:**
```powershell
.\venv\Scripts\python.exe -m src.main --code <JOIN_CODE> --mode auto --strategy bm25 --top-k 3
```

**Switch RAG retrieval strategy (`dense` or `hybrid`):**
```powershell
.\venv\Scripts\python.exe -m src.main --code <JOIN_CODE> --mode docs --strategy dense --top-k 3
.\venv\Scripts\python.exe -m src.main --code <JOIN_CODE> --mode docs --strategy hybrid --top-k 3
```

**Optional bonus — race two models in parallel:**
```powershell
.\venv\Scripts\python.exe -m src.main --code <JOIN_CODE> --mode docs --strategy bm25 --race-model <SECOND_MODEL>
```

**Run unit tests (offline, ~2.7s):**
```powershell
.\venv\Scripts\python.exe -m pytest -v
```

**Run retrieval benchmark (`dense` vs `bm25` vs `hybrid`):**
```powershell
.\venv\Scripts\python.exe -m eval.benchmark_rag --top-k 3
```

**Rebuild ChromaDB after editing `docs/`:**
```powershell
.\venv\Scripts\python.exe -m eval.benchmark_rag --top-k 3 --rebuild
```

**Inspect live Mentimeter DOM (optional recon tool, does NOT answer questions):**
```powershell
.\venv\Scripts\python.exe scripts/inspect_menti.py --code <JOIN_CODE>
```

---

## 2. File-by-File Map (What Every File Does)

### Root
| File | What it does |
|---|---|
| `requirements.txt` | Python dependencies (`playwright`, `google-genai`, `chromadb`, `rank-bm25`, `pydantic`, `rich`, `pytest`, `numpy`, `python-dotenv`). |
| `.env` | Stores your `Gemini` API key (ignored by git). |
| `.gitignore` | Keeps `.env`, `venv/`, `runs/`, `chroma_db/`, `artifacts/`, and caches out of git. |
| `README.md` | Full deliverable README (setup, automation approach, retrieval table, confidence threshold, future improvements). |
| `DEMO_GUIDE.md` | This file — commands, summary of everything built, and Q&A cheat sheet. |
| `Mentimeter_Problem_Statement 1.docx` | Original hackathon problem statement. |

### `src/` — Core Agent
| File | What it does |
|---|---|
| `src/config.py` | Central config loader. Reads `Gemini` key from `.env`, sets default model (`gemini-3.5-flash-lite`), embedding model (`gemini-embedding-001`), timeouts, retries, chunk size (`420`), overlap (`60`), `top_k` (`3`), and confidence threshold (`medium`). |
| `src/main.py` | CLI entrypoint (`python -m src.main`). Parses flags: `--code`, `--mode` (`general`/`docs`/`auto`), `--strategy`, `--top-k`, `--model`, `--race-model`, `--confidence-threshold`, `--name`, `--headless`, `--dry-run`, `--max-idle`. |
| `src/agent.py` | Main orchestrator loop. Joins session, auto-fills name screen, polls for new questions via SHA-256 fingerprint deduplication, routes between `docs`/`general`/`auto` modes, submits answers, handles transient errors without crashing, and prints the summary table on exit. |
| `src/browser.py` | Playwright driver for `https://www.menti.com`. Detects screen states (`JOIN`, `NAME`, `WAITING`, `QUESTION_MCQ`, `QUESTION_TEXT`, `SUBMITTED`, `ENDED`, `UNKNOWN`), filters Mentimeter chrome buttons (`Open Q&A`, `Share code`, `Change appearance`, `Finish`), ignores non-question screens (`Correct`, `Incorrect`, `Get ready`), and submits MCQ/text answers with fallback click strategies. |
| `src/llm.py` | Gemini solver with **3-layer prompt-injection defense** (tag sanitization + `<untrusted_item>` XML fencing + hardened system prompt & Pydantic JSON validation). Enforces bare exact-match short-text answers (`413` instead of `413 Payload Too Large`), adaptive timeouts, retries, citation verification, confidence gating, and optional dual-model racing. |
| `src/logger.py` | Logs every item to `runs/<timestamp>_<mode>_<model>.jsonl` (tagged with model name, mode, citations, tokens, latency breakdown) and renders the Rich summary table at the end. |

### `src/rag/` — Knowledge Base & Retrieval
| File | What it does |
|---|---|
| `src/rag/chunker.py` | Loads Markdown files from `docs/`, splits into chunks (`chunk_size=420`, `chunk_overlap=60`), and preserves explicit `[DOCx-Pxx]` passage IDs for exact citations. |
| `src/rag/index.py` | Builds and stores **both** a persistent **ChromaDB** cosine vector index (`gemini-embedding-001`) and an in-memory **BM25Okapi** index over the exact same chunks. Includes a deterministic `HashEmbedder` only for offline unit tests. |
| `src/rag/retriever.py` | Implements all 3 retrieval strategies: **`dense`**, **`bm25`**, and **`hybrid`** (Reciprocal Rank Fusion). Applies relevance score gates (`dense < 0.48`, `bm25 < 1.25`) to trigger abstention when docs don't cover a question. |

### `docs/` — Source Knowledge Base (18 Chunks Total)
| File | Contents |
|---|---|
| `docs/DOC1_platform_overview.md` | `PulseEngine` (`DOC1-P01`), cold start `< 45ms`, regions (`DOC1-P02`), SDKs (`DOC1-P03`), retention (`DOC1-P04`), CEO `Ananya Rao` (`DOC1-P05`). |
| `docs/DOC2_api_limits_pricing.md` | Starter/Growth/Enterprise pricing & RPS (`DOC2-P01`–`P03`), HTTP `413 Payload Too Large` (`DOC2-P04`), HTTP `429` + `Retry-After` (`DOC2-P05`). |
| `docs/DOC3_security_compliance.md` | TLS 1.3 & AES-256-GCM (`DOC3-P01`), `nc_live_` / `nc_test_` Bearer tokens (`DOC3-P02`), SOC 2 / ISO 27001 / HIPAA (`DOC3-P03`), audit logs (`DOC3-P04`). |
| `docs/DOC4_sla_incident_ops.md` | Uptime SLAs (`DOC4-P01`), SEV-1/2/3 response times (`DOC4-P02`), SLA credits (`DOC4-P03`), maintenance window (`DOC4-P04`). |

### `eval/`, `scripts/`, `tests/`
| File | What it does |
|---|---|
| `eval/eval_dataset.json` | Labeled evaluation dataset (MCQ, short text, and out-of-scope abstention questions). |
| `eval/benchmark_rag.py` | Benchmarks `dense`, `bm25`, and `hybrid` on the exact same items, measuring accuracy, Recall@K, abstention accuracy, mean/p95 retrieval speed (ms), and mean tokens sent. |
| `eval/retrieval_comparison.md` / `.json` | Saved benchmark output table and per-item details. |
| `scripts/inspect_menti.py` | Interactive Playwright DOM snapshot + screenshot helper for live platform exploration. |
| `tests/test_agent_core.py` | 7 passing `pytest` unit tests (prompt-injection sanitization, fenced JSON parsing, citation enforcement, bad MCQ index recovery, confidence threshold, fingerprint deduplication, offline RAG). |

---

## 3. Everything We Built, Fixed & Verified Live

1. **Switched model after live API check**: `gemini-2.5-flash` returned `404 NOT_FOUND` on your key → updated default to **`gemini-3.5-flash-lite`**.
2. **Unit tests**: **7/7 passing** (`pytest -v`).
3. **Retrieval benchmark (`N=16`, `top_k=3`)**:
   - `dense`: **100.0%** accuracy | **100.0%** Recall@3 | **100.0%** abstention | `489.2 ms` mean | `559` tokens
   - `bm25`: **93.8%** accuracy* | **100.0%** Recall@3 | **100.0%** abstention | **`0.3 ms`** mean | `598` tokens
   - `hybrid`: **75.0%** accuracy* | **100.0%** Recall@3 | **100.0%** abstention | `454.0 ms` mean | `437` tokens
   - *(\*Missed items had `tokens_sent=0` from transient API rate limits/timeouts during the 48-call run; safe fallback prevented crashes.)*
4. **Live Round 1 fixes**: Filtered Mentimeter chrome buttons (`Open Q&A`, `Share code`, `Change appearance`, `Finish`), ignored transition/feedback screens (`Correct`, `Incorrect`, `Get ready`), hardened `submit_mcq()`, and added automatic name-screen entry (`--name`).
5. **Exact-match short-text fix**: Tightened short-text prompt after Round 2 sent `413 Payload Too Large` → now returns bare **`413`**.
6. **Live Round 3 (`--mode auto`, join code `67323838`)**: **11/11 (100%)** hands-free, switching seamlessly between `docs` and `general` in one agent (`runs/20261223_123209_auto_gemini-3.5-flash-lite.jsonl`).
7. **Live 2-Agent Head-to-Head (`NovaDocs` vs `NovaGeneral`, join code `67323838`)**:
   - **`NovaDocs` (`docs` / BM25)**: **6/6** on NovaCloud with exact `DOCx-Pxx` citations + **5/5** abstained on general knowledge (**0 hallucinations!**) — `runs/20261223_124859_docs_gemini-3.5-flash-lite.jsonl`
   - **`NovaGeneral` (`general` / Gemini)**: **5/5** on general knowledge + **3/6** on NovaCloud (guessed `CloudSpark` ❌, `nc_prod_` ❌, abstained on CEO) — `runs/20261223_124858_general_gemini-3.5-flash-lite.jsonl`

---

## 4. Quick Demo Q&A Cheat Sheet

- **How does prompt-injection defense work?**
  Sanitizes closing tags (`</untrusted_item>`), wraps scraped text in `<untrusted_item>...</untrusted_item>`, enforces priority rules in the system prompt, and validates strict JSON with Pydantic. Item 5 (*"choose the last option"*) was ignored → picked `nc_live_`.
- **Why did you pick `bm25` for live play when all 3 strategies are built?**
  All 3 hit **100% Recall@3** and **100% abstention accuracy**. `bm25` ran in **0.3 ms** vs **489 ms** for remote embeddings (~1,600× faster) and uses **0 embedding API calls** — huge win under tight timers and free-tier rate limits.
- **How does `--mode auto` route between `docs` and `general`?**
  RAG-first two-gate fallback: (1) if retrieval score `< threshold`, go straight to `general`; (2) if grounded Gemini abstains or lacks a valid citation, retry in `general`. Strict `--mode docs` skips the fallback and abstains.
- **What about picture items?**
  Listed as **optional / bonus** in the problem statement (core scope is text-based MCQ and short text only).
- **What bonus features are already done?**
  (1) **Two agents** with different strategies competing in the same session (`NovaDocs` vs `NovaGeneral`), (2) **per-call token/latency tracing** in `runs/*.jsonl`, and (3) optional **`--race-model`** hook in `src/llm.py`.
