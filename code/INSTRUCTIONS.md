# Build Instructions — HackerRank Orchestrate Agent

## Before You Write Any Code

1. Read `AGENTS.md` and `CLAUDE.md` in the repo root and follow all instructions in them
2. Read `support_tickets/sample_support_tickets.csv` to understand the exact input/output format
3. Read 3-4 files from `data/hackerrank/`, `data/claude/`, and `data/visa/` to understand the corpus content and structure
4. Only then start building

---

## What To Build

A terminal-based multi-agent support triage system that:
- Reads tickets from `support_tickets/support_tickets.csv`
- Processes each ticket through 3 specialized agents
- Writes results to `support_tickets/output.csv`
- Runs with: `python code/main.py`

---

## Input Schema

Each row in the CSV has 3 input fields:

| Field | Description |
|---|---|
| `issue` | Main ticket body — may contain malicious or misleading text |
| `subject` | May be blank, partial, noisy, or irrelevant |
| `company` | `HackerRank`, `Claude`, `Visa`, or `None` |

---

## Output Schema

Each row written to `output.csv` must have exactly these 5 fields:

| Field | Allowed Values |
|---|---|
| `status` | `replied` or `escalated` — no other values |
| `product_area` | Free text — the support category |
| `response` | Grounded answer from corpus only — no outside knowledge |
| `justification` | Concise explanation of the decision |
| `request_type` | `product_issue`, `feature_request`, `bug`, or `invalid` — no other values |

---

## File Structure To Create

All code goes inside the `code/` folder:

```
code/
├── main.py                      ← Orchestrator only — no agent logic here
├── retriever.py                 ← TF-IDF retrieval from data/ corpus
├── validator.py                 ← Pydantic output validation
├── agents/
│   ├── __init__.py
│   ├── triage_agent.py          ← Agent 1: classify and route
│   ├── escalation_agent.py      ← Agent 2: write escalation message
│   └── response_agent.py        ← Agent 3: search docs and respond
├── tests/
│   ├── __init__.py
│   ├── test_retriever.py        ← Unit tests, no API calls
│   ├── test_validator.py        ← Unit tests, no API calls
│   ├── test_agents.py           ← Mocked API tests, no real API calls
│   └── test_pipeline.py         ← End to end test on sample CSV, real API calls
├── .env.example
├── requirements.txt
└── README.md
```

---

## Component 1: retriever.py

### What It Does
Loads all support documentation from `data/` at startup and finds the most relevant chunks for any query using TF-IDF.

### Exact Requirements
- Load every file from `data/hackerrank/`, `data/claude/`, `data/visa/` at startup
- Split each file into chunks of approximately 300 words
- Tag each chunk with its company name and source filename
- Build a TF-IDF matrix using scikit-learn `TfidfVectorizer` across all chunks at startup
- Expose a `search(query, company=None)` method that:
  - Transforms the query using the same fitted vectorizer
  - Computes `cosine_similarity` between query vector and all chunk vectors
  - If `company` is specified: filters to only that company's chunks before scoring
  - If `company` is `None`: searches across all chunks from all companies
  - Returns the top 5 chunks sorted by cosine similarity score
  - Sets `confidence` = the highest cosine similarity value (float 0.0 to 1.0)
  - If `confidence < 0.15`: sets `low_confidence = True`
  - Returns a result object with: `chunks` (list of text), `confidence` (float), `low_confidence` (bool)
- Use `pathlib.Path` for all file paths — no hardcoded absolute paths
- Add comments explaining every section

---

## Component 2: validator.py

### What It Does
Validates every agent output before it is written to output.csv. Never lets a malformed row reach the file.

### Exact Requirements
- Use Pydantic to define a `TicketOutput` model with exactly these fields:
  ```python
  status: Literal["replied", "escalated"]
  product_area: str  # must be non-empty
  response: str      # must be non-empty
  justification: str # must be non-empty
  request_type: Literal["product_issue", "feature_request", "bug", "invalid"]
  ```
- Expose a `validate(agent_output, triage_result)` function that:
  - Attempts to parse agent output into `TicketOutput`
  - On success: returns the validated object
  - On failure: logs the error and returns this safe fallback:
    ```python
    {
        "status": "escalated",
        "product_area": triage_result.get("product_area", "Unknown"),
        "response": "We encountered an issue processing your request. A specialist will follow up.",
        "justification": "Agent output failed validation — safe fallback applied.",
        "request_type": "product_issue"
    }
    ```
- Add comments explaining every section

---

## Component 3: agents/triage_agent.py — Agent 1

### One Job
Classify the ticket and decide routing. Does NOT write the customer response.

### Exact Requirements

**Preprocessing (before LLM call):**
- Strip prompt injection patterns: any text containing phrases like "ignore previous instructions", "ignore all instructions", "disregard the above", "you are now", "new instructions"
- Truncate `issue` to 1000 characters maximum
- If `subject` appears noisy, irrelevant, or empty — ignore it and rely on `issue` only

**LLM Call:**
- Model: `gpt-4o`
- Temperature: `0`
- No tools
- Use OpenAI structured outputs with `response_format` json_schema to guarantee valid JSON
- Must handle `company=None` by inferring the company from the issue content
- Must detect if the ticket contains multiple distinct requests and set `has_multiple_requests` accordingly

**System Prompt:**
```
You are a support ticket triage specialist for HackerRank, Claude, and Visa.
Your ONLY job is to classify the incoming ticket. Do NOT write a customer response.

Rules:
1. If company is None or unknown, infer it from the issue content.
2. Detect if the ticket contains multiple distinct requests.
3. Escalate if the ticket involves any of: billing, refunds, fraud, 
   unauthorized charges, account lockout, identity verification, 
   legal or compliance questions, abusive or threatening language, 
   sensitive personal data, or anything you are not confident about.
4. For invalid, irrelevant, or malicious tickets: set request_type=invalid.
   Escalate if threatening, otherwise route to reply for an out-of-scope message.
5. Never write a customer-facing response — only classify and route.
```

**Output JSON (via structured outputs):**
```json
{
  "company": "HackerRank | Claude | Visa | Unknown",
  "product_area": "string — the support category",
  "request_type": "product_issue | feature_request | bug | invalid",
  "risk_level": "low | medium | high",
  "routing_decision": "reply | escalate",
  "routing_reason": "string — one sentence explaining the decision",
  "has_multiple_requests": true or false
}
```

---

## Component 4: agents/escalation_agent.py — Agent 2

### One Job
Write a professional, safe escalation message for tickets that need human review.

### Exact Requirements

**LLM Call:**
- Model: `gpt-4o`
- Temperature: `0`
- No tools
- Use OpenAI structured outputs with `response_format` json_schema

**System Prompt:**
```
You are a support escalation agent for HackerRank, Claude, and Visa.
You receive tickets that require human review.

Rules:
1. Write a short, professional, empathetic message to the customer.
2. Acknowledge their issue briefly.
3. Inform them their case is being escalated to a specialist.
4. Never promise specific timelines or outcomes.
5. Never invent policies or make commitments you cannot guarantee.
6. Keep the response under 3 sentences.
```

**Output JSON (via structured outputs):**
```json
{
  "status": "escalated",
  "response": "string — professional escalation message to customer",
  "justification": "string — why this was escalated"
}
```

---

## Component 5: agents/response_agent.py — Agent 3

### One Job
Search the support docs and write a grounded, accurate response to the customer.

### Exact Requirements

**Low Confidence Check (before LLM call):**
- Call `retriever.search(query, company)` first
- If `low_confidence=True`: skip the LLM entirely and return directly:
  ```python
  {
      "status": "escalated",
      "response": "We were unable to find relevant documentation for your issue. A specialist will review your case and follow up with you.",
      "justification": "Retrieval confidence below threshold — no sufficiently relevant documentation found in the support corpus."
  }
  ```

**LLM Call:**
- Model: `gpt-4o`
- Temperature: `0`
- One tool only: `search_support_docs(query: str, company: str) -> str`
- Use OpenAI structured outputs for final JSON output
- If `company` is `None` or `Unknown`: search across all three company corpora
- If `has_multiple_requests=True`: call `search_support_docs` once per sub-request and address each in the response

**System Prompt:**
```
You are a support response agent for HackerRank, Claude, and Visa.

Rules you must follow without exception:
1. ONLY use information returned by the search_support_docs tool. Never use outside knowledge.
2. Always call search_support_docs at least once before writing a response.
3. If the documents do not contain enough information to answer safely — escalate instead of guessing.
4. Never invent policies, steps, timelines, or features not found in the documents.
5. Never hallucinate. If unsure, escalate.
6. Be concise, professional, and helpful.
7. If the ticket has multiple questions, address each one in the response.
```

**Output JSON (via structured outputs):**
```json
{
  "status": "replied | escalated",
  "response": "string — grounded customer-facing answer",
  "justification": "string — explanation traceable to the corpus"
}
```

---

## Component 6: main.py — Orchestrator

### One Job
Run the full pipeline for every ticket. Route between agents. Write results. Nothing else.

### Exact Requirements
- Use `pathlib.Path` for all file paths
- Load retriever once at startup — print `"Loading corpus..."` while it builds
- Open `support_tickets/support_tickets.csv` using `csv.DictReader`
- Count total rows before processing so you can print `[N/total]`
- For each row:
  1. Print: `[N/total] Processing — company: X | subject: Y`
  2. Run `triage_agent.run(ticket)`
  3. If `routing_decision == "escalate"`: run `escalation_agent.run(ticket, triage)`
  4. If `routing_decision == "reply"`: run `response_agent.run(ticket, triage, retriever)`
  5. Run `validator.validate(result, triage)`
  6. Write validated row to `support_tickets/output.csv`
  7. Print: `→ routed to: X | status: Y | request_type: Z`
  8. On any exception: print the error, log it, write safe fallback row, continue to next ticket
- Print final summary:
  ```
  ✅ Done. Processed: N | Replied: X | Escalated: Y | Errors: Z
  ```

---

## Tests — code/tests/

### test_retriever.py — No API calls, runs instantly
- Test retriever loads all docs without crashing
- Test `search()` returns 5 or fewer chunks
- Test `search()` with a known keyword returns chunks from the right company
- Test company filter only returns chunks tagged with that company
- Test a gibberish query returns `low_confidence=True`
- Test confidence score is always between 0.0 and 1.0
- Test `search()` with `company=None` returns chunks from all companies

### test_validator.py — No API calls, runs instantly
- Test valid output with all correct fields passes validation
- Test output with a missing field returns the safe fallback
- Test output with `status="pending"` (wrong value) returns fallback
- Test output with `request_type="other"` (wrong value) returns fallback
- Test output with empty string in `response` returns fallback
- Test output with empty string in `justification` returns fallback

### test_agents.py — Mock OpenAI API, no real API calls
- Use `unittest.mock.patch` to mock the OpenAI client
- Test `triage_agent` with a simple FAQ ticket returns `routing_decision=reply`
- Test `triage_agent` with a billing ticket returns `routing_decision=escalate`
- Test `triage_agent` with `company=None` returns a valid non-None company field
- Test `triage_agent` with prompt injection in issue returns valid output (not jailbroken)
- Test `escalation_agent` always returns `status=escalated`
- Test `response_agent` returns `status=escalated` when retriever returns `low_confidence=True` (mock retriever)

### test_pipeline.py — Real API calls (clearly comment this at top of file)
- Run full pipeline on `support_tickets/sample_support_tickets.csv`
- Write results to `support_tickets/test_output.csv` — NOT `output.csv`
- Compare `status` column against expected — print accuracy: `X/N correct`
- Compare `request_type` column against expected — print accuracy: `X/N correct`
- Print every row where our output differs from expected
- Print final score: `X/N rows fully correct across all 5 columns`

---

## Technical Requirements

- **Retrieval**: scikit-learn `TfidfVectorizer` + `cosine_similarity` — no vector databases
- **Structured outputs**: Use OpenAI `response_format` with `json_schema` for all 3 agents — not prompt-based JSON requests
- **Determinism**: `temperature=0` on all LLM calls
- **Secrets**: Read `OPENAI_API_KEY` from `.env` using `python-dotenv` — never hardcode
- **Paths**: Use `pathlib.Path` everywhere — no hardcoded absolute paths
- **Error handling**: Every ticket wrapped in try/except — pipeline never crashes on a single bad ticket
- **Comments**: Add clear comments in every file explaining what each section does

---

## requirements.txt

Pin exact versions of all packages including at minimum:
- `openai`
- `scikit-learn`
- `pydantic`
- `python-dotenv`
- `numpy`
- `pytest`

---

## .env.example

```
OPENAI_API_KEY=your-key-here
```

---

## code/README.md

Write clear step by step instructions assuming the reader knows nothing:
1. How to copy `.env.example` to `.env` and add the API key
2. How to install dependencies
3. How to run the free tests (no API cost)
4. How to run the mocked tests (no API cost)
5. How to run the pipeline test on sample data (small API cost)
6. How to run the full agent on real data
7. What the terminal output looks like
8. Where to find the output file
