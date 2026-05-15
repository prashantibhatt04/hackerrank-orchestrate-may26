# HackerRank Orchestrate - Support Ticket Agent

🏆 **Ranked 83rd out of 1,349** - HackerRank Orchestrate Hackathon (May 2026)

Built for the HackerRank Orchestrate Hackathon (May 2026). Reads customer
support tickets from a CSV, routes each one through a three-agent AI pipeline,
and writes grounded responses or escalations to an output CSV. Supports both
OpenAI GPT-4o and local Ollama models.

---

## 🏗️ Architecture

```
main.py  (orchestrator - reads support_tickets.csv, writes output.csv)
  │
  ├─ Step 1 ─ triage_agent.py      → classify ticket, decide route (reply / escalate)
  │               └── llm_client.py → OpenAI GPT-4o or local Ollama
  │
  ├─ Step 2a ─ escalation_agent.py  → write escalation message  [if route == escalate]
  │               └── llm_client.py
  │
  ├─ Step 2b ─ response_agent.py    → search docs, write grounded reply  [if route == reply]
  │               ├── retriever.py  → TF-IDF search over data/ corpus (774 markdown docs)
  │               └── llm_client.py
  │
  └─ Step 3 ─ validator.py         → Pydantic schema validation of final output
```

**Shared utilities**
- `llm_client.py` - unified interface; routes to OpenAI or Ollama based on `USE_LOCAL_MODEL`
- `fallbacks.py` - single source of truth for all fallback response strings; imported by every agent
- `retriever.py` - loads the `data/` corpus at startup, exposes `search(query, company)` with a low-confidence flag

---

## 💡 Key Design Decisions

**3 agents instead of 1** - Each agent has exactly one job: triage classifies, escalation writes the escalation message, response searches docs and writes the reply. This makes each prompt smaller and more focused, easier to debug, and simpler to tune independently.

**TF-IDF over embeddings** - The support corpus is keyword-heavy documentation. TF-IDF retrieval is fast, requires no extra API calls, and performs well on exact-match queries like feature names and error codes. No vector database needed.

**Prompt injection detection built into triage** - The triage agent strips known injection patterns (`ignore previous instructions`, `DROP TABLE`, etc.) before any text reaches the LLM. Gibberish and empty inputs are short-circuited before any API call is made.

**Low-confidence retrieval fallback** - If the TF-IDF search returns a confidence score below threshold, the response agent escalates immediately without calling the LLM. This avoids hallucinated answers when the corpus has no relevant content.

**Pydantic validation as a hard guardrail** - Every agent output is validated against a strict schema before it reaches `output.csv`. If validation fails, a safe fallback row is written instead of a malformed one.

---

## 📋 Prerequisites

- Python 3.10 or higher
- An OpenAI API key (for GPT-4o)
- Or a local [Ollama](https://ollama.com) instance (optional)

---

## ⚙️ Setup

### 1. Copy `.env.example` to `.env` and add your OpenAI API key

```bash
cp code/.env.example code/.env
# Then open code/.env and set your key:
# OPENAI_API_KEY=sk-...
# USE_LOCAL_MODEL=false   ← set to true only if running Ollama locally
```

> **Note:** `.env.example` ships with `USE_LOCAL_MODEL=false` as a safe default. Set `USE_LOCAL_MODEL=true` only if you want to run against a local Ollama instance instead of OpenAI.

### 2. Install dependencies

```bash
pip install -r code/requirements.txt
```

---

## 🧪 Running the tests

### 3. Free tests - no API calls (runs instantly)

These tests exercise the retriever (TF-IDF search) and the Pydantic validator with no network calls:

```bash
pytest code/tests/test_retriever.py code/tests/test_validator.py -v
```

### 4. Mocked agent tests - no API calls

These tests use `unittest.mock` to intercept OpenAI calls:

```bash
pytest code/tests/test_agents.py -v
```

### 5. Pipeline test on sample data - small API cost

Runs the full pipeline on `support_tickets/sample_support_tickets.csv` and writes results to `support_tickets/test_output.csv`:

```bash
pytest code/tests/test_pipeline.py -v -s
```

### 6. Gold benchmark - edge cases and risk tickets

Runs the full pipeline against a curated 29-ticket benchmark (`code/tests/gold_test_set_final.csv`) covering easy, hard, risk, and edge-case categories. Writes detailed results to `code/tests/gold_test_output.csv`.

```bash
pytest code/tests/test_gold.py -v -s
```

Or run directly without pytest:

```bash
python code/tests/test_gold.py
```

**Estimated API cost:** $0.30–0.50 (29 tickets × 2 LLM calls each).

The gold test prints:

- Escalation Precision / Recall / F1
- 4×4 request_type confusion matrix (`bug` / `feature_request` / `product_issue` / `invalid`)
- Per-category breakdown (easy / hard / risk / edge-case)
- Schema validation pass rate
- `❌ CRITICAL MISS` for false negatives (missed escalations)
- `⚠️  UNNECESSARY ESCALATION` for false positives

Output columns in `gold_test_output.csv`:

| Column | Description |
|---|---|
| `issue` | Original ticket text |
| `subject` | Ticket subject |
| `company` | HackerRank / Claude / Visa / Unknown |
| `category` | easy / hard / risk / edge-case |
| `expected_status` | Ground-truth status |
| `got_status` | Agent output status |
| `expected_request_type` | Ground-truth request type |
| `got_request_type` | Agent output request type |
| `expected_product_area` | Ground-truth product area |
| `got_product_area` | Agent output product area |
| `should_escalate` | true/false |
| `validation_passed` | Whether Pydantic schema validation passed |
| `response` | Customer-facing response text |
| `notes` | Any mismatch notes |

---

## 🚀 Running the full agent

### 7. Process all real tickets

```bash
python code/main.py
```

This will:
1. Print `Loading corpus...` while building the TF-IDF index over all docs in `data/`.
2. Process every row in `support_tickets/support_tickets.csv`.
3. Print progress for each ticket: `[N/total] Processing - company: X | subject: Y`
4. Print routing result per ticket: `→ routed to: reply | status: replied | request_type: product_issue`
5. Print a final summary line.

---

## 📺 Terminal output example

```
Loading corpus...
Corpus loaded.

[1/50] Processing - company: HackerRank | subject: Test Active in the system
  → routed to: reply | status: replied | request_type: product_issue
[2/50] Processing - company: None | subject: (none)
  → routed to: escalate | status: escalated | request_type: bug
...
✅ Done. Processed: 50 | Replied: 38 | Escalated: 12 | Errors: 0
Output written to: /path/to/support_tickets/output.csv
```

---

## 📄 Output file

Results are written to `support_tickets/output.csv` with these columns:

| Column | Values |
|---|---|
| `status` | `replied` or `escalated` |
| `product_area` | Support category (free text) |
| `response` | Customer-facing answer, grounded in the corpus |
| `justification` | Explanation of the decision |
| `request_type` | `product_issue`, `feature_request`, `bug`, or `invalid` |

---

## 🔀 Switching between OpenAI and Ollama

Set `USE_LOCAL_MODEL=true` in `code/.env` to route all LLM calls to a local [Ollama](https://ollama.com) instance (`http://localhost:11434`). The default model is `qwen2.5-coder:32b`. All agent prompts and structured-output schemas work with both backends.

```bash
# .env
USE_LOCAL_MODEL=false   # OpenAI GPT-4o (default)
USE_LOCAL_MODEL=true    # Local Ollama (qwen2.5-coder:32b)
```
