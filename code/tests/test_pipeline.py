#File to run test using sample_support_tickets.csv through the full pipeline (triage, response/escalation, validation). 
print("Starting...", flush=True)  # must be first — before any import that could fail

import sys
import traceback

print("Script loaded", flush=True)

try:
    import csv
    from pathlib import Path

    import pytest
    from dotenv import load_dotenv

    print("Standard imports OK", flush=True)

    # Load .env before importing anything that reads env vars
    load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")
    load_dotenv(dotenv_path=Path(__file__).parent.parent.parent / ".env")

    sys.path.insert(0, str(Path(__file__).parent.parent))

    print("Loading project modules...", flush=True)

    from agents import escalation_agent, response_agent, triage_agent
    from retriever import Retriever
    from validator import validate

    print("Project modules loaded OK", flush=True)

except Exception as e:
    print(f"ERROR during import: {e}", flush=True)
    traceback.print_exc()
    sys.exit(1)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parent.parent.parent
SAMPLE_CSV = REPO_ROOT / "support_tickets" / "sample_support_tickets.csv"
TEST_OUTPUT_CSV = REPO_ROOT / "support_tickets" / "test_output.csv"

OUTPUT_FIELDS = ["issue","subject","company", "response", "product_area", "status", "request_type", "justification"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def retriever():
    print("\nLoading corpus...", flush=True)
    try:
        r = Retriever()
    except Exception as e:
        print(f"ERROR loading corpus: {e}", flush=True)
        traceback.print_exc()
        raise
    print("Corpus ready.", flush=True)
    return r


@pytest.fixture(scope="module")
def sample_rows():
    with open(SAMPLE_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Helper: run one ticket through the full pipeline
# ---------------------------------------------------------------------------

def _run_ticket(ticket: dict, retriever: Retriever) -> dict:
    triage = triage_agent.run(ticket)
    routing = triage.get("routing_decision", "escalate")

    if routing == "escalate":
        agent_out = escalation_agent.run(ticket, triage)
    else:
        agent_out = response_agent.run(ticket, triage, retriever)

    merged = {
        "issue":         ticket.get("issue", ""),
        "subject":       ticket.get("subject", ""),
        "company":       ticket.get("company", ""),
        "status":        agent_out.get("status", "escalated"),
        "product_area":  triage.get("product_area", "Unknown"),
        "response":      agent_out.get("response", ""),
        "justification": agent_out.get("justification", ""),
        "request_type":  triage.get("request_type", "product_issue"),
    }
    return validate(merged, triage)


# ---------------------------------------------------------------------------
# Main pipeline test
# ---------------------------------------------------------------------------

def test_full_pipeline_on_sample_data(retriever, sample_rows):
    """
    WARNING: makes real API calls (OpenAI or Ollama).
    Writes results to test_output.csv — never overwrites output.csv.
    """
    try:
        results = []
        errors = 0
        total = len(sample_rows)

        for idx, row in enumerate(sample_rows, 1):
            ticket = {
                "issue":   row.get("Issue", "") or "",
                "subject": row.get("Subject", "") or "",
                "company": row.get("Company", "") or "",
            }
            print(f"Processing ticket {idx} of {total}...", flush=True)
            try:
                result = _run_ticket(ticket, retriever)
            except Exception as e:
                print(f"  ERROR on ticket {idx}: {e}", flush=True)
                traceback.print_exc()
                result = {
                    "issue":         ticket.get("issue", ""),
                    "subject":       ticket.get("subject", ""),
                    "company":       ticket.get("company", ""),
                    "status":        "escalated",
                    "product_area":  "Unknown",
                    "response":      "Error during processing.",
                    "justification": str(e),
                    "request_type":  "product_issue",
                }
                errors += 1

            result["_expected_status"] = (row.get("Status", "") or "").strip().lower()
            result["_expected_request_type"] = (row.get("Request Type", "") or "").strip().lower()
            results.append(result)

        # Write test_output.csv (NOT output.csv)
        TEST_OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        with open(TEST_OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            for r in results:
                writer.writerow({k: r[k] for k in OUTPUT_FIELDS})

        n = len(results)
        has_expected = any(r["_expected_status"] for r in results)

        print(f"\n{'='*60}", flush=True)
        print(f"Pipeline results on {n} tickets", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"Errors during run: {errors}", flush=True)

        if has_expected:
            def _norm(s: str) -> str:
                s = s.strip().lower()
                if s == "escalate":
                    return "escalated"
                if s == "reply":
                    return "replied"
                return s

            status_correct = sum(
                1 for r in results if r["status"].lower() == _norm(r["_expected_status"])
            )
            request_type_correct = sum(
                1 for r in results if r["request_type"].lower() == r["_expected_request_type"]
            )
            fully_correct = sum(
                1 for r in results
                if r["status"].lower() == _norm(r["_expected_status"])
                and r["request_type"].lower() == r["_expected_request_type"]
            )
            print(f"Status accuracy:       {status_correct}/{n} correct", flush=True)
            print(f"Request type accuracy: {request_type_correct}/{n} correct", flush=True)
            print(f"{'='*60}", flush=True)

            mismatches = [
                r for r in results
                if r["status"].lower() != _norm(r["_expected_status"])
                or r["request_type"].lower() != r["_expected_request_type"]
            ]
            if mismatches:
                print(f"\nMismatched rows ({len(mismatches)}):", flush=True)
                for r in mismatches:
                    print(
                        f"  status: got={r['status']} expected={r['_expected_status']} | "
                        f"request_type: got={r['request_type']} expected={r['_expected_request_type']}",
                        flush=True,
                    )

            print(f"\nFinal score: {fully_correct}/{n} rows fully correct across status + request_type", flush=True)
        else:
            print(f"{'='*60}", flush=True)
            print("(No expected values in CSV — accuracy comparison skipped)", flush=True)

        print(f"Output written to: {TEST_OUTPUT_CSV}", flush=True)

        assert errors < n, f"Too many errors: {errors}/{n} tickets failed"

    except Exception as e:
        print(f"\nERROR: {e}", flush=True)
        traceback.print_exc()
        raise
    finally:
        print("Done", flush=True)


# ---------------------------------------------------------------------------
# Direct execution support: python3 code/tests/test_pipeline.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        print("Running in script mode (no pytest)...", flush=True)
        r = Retriever()
        print("Corpus ready.", flush=True)

        with open(SAMPLE_CSV, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        test_full_pipeline_on_sample_data(r, rows)
    except Exception as e:
        print(f"ERROR: {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)
