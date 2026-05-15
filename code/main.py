"""
main.py — Orchestrator for the HackerRank Orchestrate support-ticket pipeline.

Reads every ticket from support_tickets/support_tickets.csv, routes it through
the three-agent pipeline, validates the output, and writes results to
support_tickets/output.csv. No agent logic lives here.

Usage:
    python code/main.py
"""

import csv
import logging
import time
import traceback
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the repo root (or code/ if that's where .env lives)
load_dotenv(dotenv_path=Path(__file__).parent / ".env")
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

# ---------------------------------------------------------------------------
# Internal imports (after env is loaded so submodules can read env vars)
# ---------------------------------------------------------------------------
from agents import escalation_agent, response_agent, triage_agent
from retriever import Retriever
from validator import validate

# ---------------------------------------------------------------------------
# Paths (all relative to repo root so the script is portable)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parent.parent
TICKETS_CSV = REPO_ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_CSV = REPO_ROOT / "support_tickets" / "output.csv"

# Output column order
OUTPUT_FIELDS = ["status", "product_area", "response", "justification", "request_type"]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("main")


def _error_fallback(triage: dict | None = None) -> dict:
    """Safe row written when a ticket causes an unhandled exception."""
    return {
        "status": "escalated",
        "product_area": (triage or {}).get("product_area", "Unknown"),
        "response": (
            "We encountered an unexpected error processing your request. "
            "A specialist will follow up."
        ),
        "justification": "Unhandled exception in pipeline — safe fallback applied.",
        "request_type": "product_issue",
    }


def main() -> None:
    # ------------------------------------------------------------------
    # Load the corpus once at startup
    # ------------------------------------------------------------------
    print("Loading corpus...")
    retriever = Retriever()
    print("Corpus loaded.\n")

    # ------------------------------------------------------------------
    # Read all tickets so we can display [N/total]
    # ------------------------------------------------------------------
    with open(TICKETS_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)

    # ------------------------------------------------------------------
    # Open output file and write header
    # ------------------------------------------------------------------
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_file = open(OUTPUT_CSV, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_file, fieldnames=OUTPUT_FIELDS)
    writer.writeheader()

    # Counters for the final summary
    replied = 0
    escalated = 0
    errors = 0

    # ------------------------------------------------------------------
    # Process each ticket
    # ------------------------------------------------------------------
    for idx, row in enumerate(rows, 1):
        ticket = {
            "issue":   row.get("Issue", "") or "",
            "subject": row.get("Subject", "") or "",
            "company": row.get("Company", "") or "",
        }

        company_display = ticket["company"] or "None"
        subject_display = (ticket["subject"] or "(none)")[:50]
        print(f"[{idx}/{total}] Processing — company: {company_display} | subject: {subject_display}")

        triage_result = None
        result = None

        try:
            # Step 1 — triage
            triage_result = triage_agent.run(ticket)
            routing = triage_result.get("routing_decision", "escalate")

            # Step 2 — route to escalation or response agent
            if routing == "escalate":
                agent_output = escalation_agent.run(ticket, triage_result)
            else:
                agent_output = response_agent.run(ticket, triage_result, retriever)

            # Merge product_area and request_type from triage into agent output
            merged = {
                "status":        agent_output.get("status", "escalated"),
                "product_area":  triage_result.get("product_area", "Unknown"),
                "response":      agent_output.get("response", ""),
                "justification": agent_output.get("justification", ""),
                "request_type":  triage_result.get("request_type", "product_issue"),
            }

            # Step 3 — validate
            result = validate(merged, triage_result)

        except Exception as exc:
            logger.error("Error on ticket %d/%d: %s", idx, total, exc)
            logger.debug(traceback.format_exc())
            result = _error_fallback(triage_result)
            errors += 1

        # Step 4 — write row
        writer.writerow({k: result[k] for k in OUTPUT_FIELDS})
        out_file.flush()

        # Step 5 — progress line
        status = result["status"]
        rtype = result["request_type"]
        routed_to = triage_result.get("routing_decision", "error") if triage_result else "error"
        print(f"  → routed to: {routed_to} | status: {status} | request_type: {rtype}")

        if status == "replied":
            replied += 1
        else:
            escalated += 1

        time.sleep(3)  # pace API calls to stay under TPM rate limit

    out_file.close()

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print(
        f"\n✅ Done. Processed: {total} | "
        f"Replied: {replied} | "
        f"Escalated: {escalated} | "
        f"Errors: {errors}"
    )
    print(f"Output written to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
