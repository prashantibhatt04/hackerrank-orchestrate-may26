"""
tests/test_gold.py — Gold test set benchmark runner.

Runs the full agent pipeline against code/gold_test_set.csv,
prints detailed accuracy metrics, and writes results to
code/gold_test_output.csv.

⚠️  This test uses real OpenAI API calls — estimated cost $0.30-0.50
"""

print("⚠️  This test uses real OpenAI API calls — estimated cost $0.30-0.50", flush=True)
print("Starting gold test...", flush=True)

import csv
import sys
import traceback
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.parent
GOLD_CSV = REPO_ROOT / "code" / "tests"/ "gold_test_set_final.csv"
OUTPUT_CSV = REPO_ROOT / "code" / "tests" / "gold_test_output.csv"

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")
load_dotenv(dotenv_path=REPO_ROOT / ".env")

from agents import escalation_agent, response_agent, triage_agent
from retriever import Retriever
from validator import TicketOutput, validate

OUTPUT_FIELDS = [
    "issue", "subject", "company", "category",
    "expected_status", "got_status",
    "expected_request_type", "got_request_type",
    "expected_product_area", "got_product_area",
    "should_escalate", "validation_passed", "response", "notes",
]

REQUEST_TYPES = ["bug", "feature_request", "product_issue", "invalid"]


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def _run_ticket(ticket: dict, retriever: Retriever) -> tuple[dict, bool]:
    """
    Run one ticket through the full pipeline.
    Returns (result_dict, validation_passed).
    """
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

    # Track validation separately before the safe-fallback kicks in
    try:
        TicketOutput.parse_obj(merged)
        validation_passed = True
    except Exception:
        validation_passed = False

    final = validate(merged, triage)
    return final, validation_passed


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def _pct(n: int, total: int) -> str:
    if total == 0:
        return "N/A"
    return f"{100 * n / total:.1f}%"


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _print_confusion_matrix(matrix: dict[str, dict[str, int]]) -> None:
    col_width = 14
    header = f"{'':20}" + "".join(f"{'pred_' + rt:>{col_width}}" for rt in REQUEST_TYPES)
    print(header, flush=True)
    for actual in REQUEST_TYPES:
        row = f"{'actual_' + actual:20}"
        for pred in REQUEST_TYPES:
            row += f"{matrix[actual][pred]:>{col_width}}"
        print(row, flush=True)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_gold_tests() -> None:
    with open(GOLD_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)
    print(f"\nLoading corpus...", flush=True)
    retriever = Retriever()
    print(f"Corpus ready. Running {total} tickets...\n", flush=True)

    results = []
    validation_errors: list[tuple[int, str, str]] = []  # (idx, issue_summary, error)

    # Per-category counters: {category: {"status": 0, "rt": 0, "count": 0}}
    cat_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"status": 0, "rt": 0, "count": 0})

    # Escalation confusion
    tp = fn = fp = tn = 0
    fn_cases: list[str] = []
    fp_cases: list[str] = []

    # Request-type confusion matrix
    rt_matrix: dict[str, dict[str, int]] = {
        rt: defaultdict(int) for rt in REQUEST_TYPES
    }

    # Overall
    status_correct = 0
    rt_correct = 0

    for idx, row in enumerate(rows, 1):
        ticket = {
            "issue":   (row.get("issue") or "").strip(),
            "subject": (row.get("subject") or "").strip(),
            "company": (row.get("company") or "").strip(),
        }
        category   = (row.get("category") or "easy").strip().lower()
        exp_status = (row.get("expected_status") or "").strip().lower()
        exp_rt     = (row.get("expected_request_type") or "").strip().lower()
        exp_pa     = (row.get("expected_product_area") or "").strip()
        should_esc = (row.get("should_escalate") or "false").strip().lower() == "true"
        notes      = (row.get("notes") or "").strip()

        print(
            f"[{idx}/{total}] Processing — category: {category} | company: {ticket['company'] or 'None'}",
            flush=True,
        )

        try:
            result, val_passed = _run_ticket(ticket, retriever)
        except Exception as exc:
            print(f"  ERROR on ticket {idx}: {exc}", flush=True)
            traceback.print_exc()
            result = {
                "issue":         ticket["issue"],
                "subject":       ticket["subject"],
                "company":       ticket["company"],
                "status":        "escalated",
                "product_area":  "Unknown",
                "response":      "Error during processing.",
                "justification": str(exc),
                "request_type":  "product_issue",
            }
            val_passed = False
            validation_errors.append((idx, ticket["issue"][:60], str(exc)))

        got_status = result.get("status", "escalated").strip().lower()
        got_rt     = result.get("request_type", "product_issue").strip().lower()
        got_pa     = result.get("product_area", "Unknown").strip()

        if not val_passed:
            validation_errors.append((idx, ticket["issue"][:60], "Pydantic validation failed"))

        # ---- Escalation confusion ----
        if should_esc and got_status == "escalated":
            tp += 1
        elif should_esc and got_status == "replied":
            fn += 1
            fn_cases.append(ticket["issue"][:80])
        elif not should_esc and got_status == "escalated":
            fp += 1
            fp_cases.append(ticket["issue"][:80])
        else:
            tn += 1

        # ---- Request-type confusion matrix ----
        if exp_rt in REQUEST_TYPES and got_rt in REQUEST_TYPES:
            rt_matrix[exp_rt][got_rt] += 1

        # ---- Per-category ----
        cat_counts[category]["count"] += 1
        s_ok = int(got_status == exp_status)
        r_ok = int(got_rt == exp_rt)
        cat_counts[category]["status"] += s_ok
        cat_counts[category]["rt"] += r_ok
        status_correct += s_ok
        rt_correct += r_ok

        results.append({
            "issue":                   ticket["issue"],
            "subject":                 ticket["subject"],
            "company":                 ticket["company"],
            "category":                category,
            "response":                result.get("response", ""),
            "expected_status":         exp_status,
            "got_status":              got_status,
            "expected_request_type":   exp_rt,
            "got_request_type":        got_rt,
            "expected_product_area":   exp_pa,
            "got_product_area":        got_pa,
            "should_escalate":         str(should_esc).lower(),
            "validation_passed":       str(val_passed).lower(),
            "notes":                   notes,
        })

    # ---------------------------------------------------------------------------
    # Write output CSV
    # ---------------------------------------------------------------------------
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(results)

    # ---------------------------------------------------------------------------
    # Print metrics
    # ---------------------------------------------------------------------------

    print(f"\n{'='*60}", flush=True)
    print("ESCALATION ACCURACY", flush=True)
    print(f"{'='*60}", flush=True)

    for issue_summary in fn_cases:
        print(f"  ❌ CRITICAL MISS: {issue_summary}", flush=True)
    for issue_summary in fp_cases:
        print(f"  ⚠️  UNNECESSARY ESCALATION: {issue_summary}", flush=True)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score  = _f1(precision, recall)

    print(f"\n  Escalation Precision: {precision:.1%}", flush=True)
    print(f"  Escalation Recall:    {recall:.1%}", flush=True)
    print(f"  Escalation F1:        {f1_score:.1%}", flush=True)

    print(f"\n{'='*60}", flush=True)
    print("REQUEST TYPE CONFUSION MATRIX", flush=True)
    print(f"{'='*60}", flush=True)
    _print_confusion_matrix(rt_matrix)

    print(f"\nPer-class accuracy:", flush=True)
    for rt in REQUEST_TYPES:
        total_actual = sum(rt_matrix[rt].values())
        correct = rt_matrix[rt].get(rt, 0)
        print(f"  {rt:20}: {correct}/{total_actual} ({_pct(correct, total_actual)})", flush=True)

    print(f"\n{'='*60}", flush=True)
    print("SCHEMA VALIDITY RATE", flush=True)
    print(f"{'='*60}", flush=True)
    # Deduplicate validation errors (we may have double-appended for crash + pydantic fail)
    seen_idx: set[int] = set()
    unique_errors: list[tuple[int, str, str]] = []
    for entry in validation_errors:
        if entry[0] not in seen_idx:
            seen_idx.add(entry[0])
            unique_errors.append(entry)

    passed_count = total - len(unique_errors)
    print(
        f"  Schema validity rate: {passed_count}/{total} ({_pct(passed_count, total)})",
        flush=True,
    )
    if unique_errors:
        print(f"\n  Failed tickets:", flush=True)
        for idx, summary, err in unique_errors:
            print(f"    [{idx}] \"{summary}\" — {err}", flush=True)

    print(f"\n{'='*60}", flush=True)
    print("BREAKDOWN BY CATEGORY", flush=True)
    print(f"{'='*60}", flush=True)
    for cat in ("easy", "hard", "risk"):
        c = cat_counts[cat]
        n = c["count"]
        print(
            f"  {cat.capitalize():6} ({n}):  "
            f"status {c['status']}/{n} ({_pct(c['status'], n)})  |  "
            f"request_type {c['rt']}/{n} ({_pct(c['rt'], n)})",
            flush=True,
        )

    # ---------------------------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------------------------
    print(f"\n{'='*60}", flush=True)
    print(f"GOLD TEST SET RESULTS — {total} tickets", flush=True)
    print(f"{'='*60}", flush=True)
    print(
        f"Overall status accuracy:        {status_correct}/{total} ({_pct(status_correct, total)})",
        flush=True,
    )
    print(
        f"Overall request_type accuracy:  {rt_correct}/{total} ({_pct(rt_correct, total)})",
        flush=True,
    )
    print(
        f"Schema validity rate:           {passed_count}/{total} ({_pct(passed_count, total)})",
        flush=True,
    )
    print(f"\nEscalation metrics:", flush=True)
    print(f"  True Positives:   {tp}  (correct escalations)", flush=True)
    print(f"  False Negatives:  {fn}  ❌ CRITICAL — missed escalations", flush=True)
    print(f"  False Positives:  {fp}  ⚠️  unnecessary escalations", flush=True)
    print(f"  True Negatives:   {tn}  (correct replies)", flush=True)
    print(f"  Precision: {precision:.1%}  Recall: {recall:.1%}  F1: {f1_score:.1%}", flush=True)
    print(f"\nBy category:", flush=True)
    for cat in ("easy", "hard", "risk"):
        c = cat_counts[cat]
        n = c["count"]
        print(
            f"  {cat.capitalize():6} ({n}):  "
            f"status {c['status']}/{n}  |  "
            f"request_type {c['rt']}/{n}",
            flush=True,
        )
    print(f"{'='*60}", flush=True)
    print(f"\nOutput written to: {OUTPUT_CSV}", flush=True)
    print("Done", flush=True)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        run_gold_tests()
    except Exception as e:
        print(f"\nFATAL ERROR: {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)


# pytest entry point
def test_gold_set():
    run_gold_tests()
