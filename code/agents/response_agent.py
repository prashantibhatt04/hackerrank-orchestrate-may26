"""
agents/response_agent.py — Agent 3: search docs and write a grounded response.

Checks retrieval confidence first — if low, escalates without any LLM call.
Otherwise retrieves relevant chunks directly and passes them as context to
llm_client.chat(), which routes to either OpenAI or local Ollama.
"""

from typing import Optional

import llm_client
from fallbacks import FALLBACK_EMPTY_INPUT, FALLBACK_NO_CORPUS, FALLBACK_OUT_OF_SCOPE
from retriever import Retriever

# ---------------------------------------------------------------------------
# Structured-output schema (used by OpenAI; ignored by Ollama)
# ---------------------------------------------------------------------------

_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "response_output",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["replied", "escalated"],
                },
                "response": {
                    "type": "string",
                    "description": "Grounded customer-facing answer",
                },
                "justification": {
                    "type": "string",
                    "description": "Explanation traceable to the corpus",
                },
            },
            "required": ["status", "response", "justification"],
            "additionalProperties": False,
        },
    },
}

_SYSTEM_PROMPT = """\
You are a support response agent for HackerRank, Claude, and Visa.

Rules:
1. Default to status "replied". Use the provided documentation excerpts to write a helpful answer.
2. Use "escalated" ONLY when the documentation is entirely absent OR the issue is an active billing dispute, fraud, or account lockout. When in doubt, reply using the available docs.
3. Always write a complete, non-empty response using information from the excerpts.
4. Always provide a non-empty justification referencing which Excerpt(s) you used.
5. Never invent information not present in the documentation.
6. IF status is "escalated", the response MUST be EXACTLY: \
"We could not find relevant information in our support corpus for your issue. \
Your case is being escalated to a human agent who will follow up with you."

Return JSON with keys: status, response, justification.\
"""

# ---------------------------------------------------------------------------
# Retrieval helper
# ---------------------------------------------------------------------------

def _fetch_context(
    retriever: Retriever,
    query: str,
    company_filter: Optional[str],
) -> str:
    """Run a retrieval query and format the top chunks as a labelled text block."""
    result = retriever.search(query, company=company_filter)
    if not result.chunks:
        return "(No relevant documentation found.)"
    sections = [f"[Excerpt {i}]\n{chunk}" for i, chunk in enumerate(result.chunks, 1)]
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Public run() function
# ---------------------------------------------------------------------------

def run(ticket: dict, triage: dict, retriever: Retriever) -> dict:
    """
    Search the support corpus and produce a grounded customer response.

    Retrieval is done directly (not via LLM tool calls) so the same code path
    works for both OpenAI and local Ollama backends.

    Args:
        ticket:    Original ticket dict (issue, subject, company).
        triage:    Triage output dict from triage_agent.run().
        retriever: Loaded Retriever instance shared across all tickets.

    Returns:
        Dict with keys: status ("replied" | "escalated"), response, justification.
    """
    issue = ticket.get("issue", "")
    company = triage.get("company", "Unknown")
    has_multiple = triage.get("has_multiple_requests", False)

    # Normalise company for the retriever filter
    company_filter: Optional[str] = (
        None if company in ("Unknown", "None", None, "") else company
    )

    # ------------------------------------------------------------------
    # Invalid tickets — reply with out-of-scope message, skip retrieval
    # ------------------------------------------------------------------
    if triage.get("request_type") == "invalid":
        return {
            "status": "replied",
            "response": FALLBACK_OUT_OF_SCOPE,
            "justification": "Ticket classified as invalid/out-of-scope by triage.",
        }

    # ------------------------------------------------------------------
    # Low-confidence early exit — skip the LLM entirely
    # ------------------------------------------------------------------
    pre_check = retriever.search(issue, company=company_filter)
    if pre_check.low_confidence:
        if len(issue.strip()) < 10:
            return {
                "status": "escalated",
                "response": FALLBACK_EMPTY_INPUT,
                "justification": "Input too short — insufficient information to process.",
            }
        return {
            "status": "escalated",
            "response": FALLBACK_NO_CORPUS,
            "justification": "Retrieval confidence below threshold — no relevant documentation found in support corpus.",
        }

    # ------------------------------------------------------------------
    # Retrieve context — one extra search per sub-request when flagged
    # ------------------------------------------------------------------
    context_block = _fetch_context(retriever, issue, company_filter)

    if has_multiple:
        # Split on common delimiters and search for each part separately
        parts = [p.strip() for p in issue.replace("?", "?\n").splitlines() if p.strip()]
        for part in parts[:3]:  # cap at 3 sub-queries to avoid excessive calls
            extra = _fetch_context(retriever, part, company_filter)
            if extra not in context_block:
                context_block += f"\n\n{extra}"

    # ------------------------------------------------------------------
    # Build the user message with embedded documentation
    # ------------------------------------------------------------------
    hint = " Address each sub-request separately in your response." if has_multiple else ""

    user_message = (
        f"Company: {company}\n"
        f"Product area: {triage.get('product_area', '')}\n\n"
        f"Relevant documentation:\n{context_block}\n\n"
        f"Customer issue:\n{issue[:1000]}"
        f"{hint}"
    )

    result = llm_client.chat(
        messages=[{"role": "user", "content": user_message}],
        system_prompt=_SYSTEM_PROMPT,
        response_schema=_RESPONSE_SCHEMA,
    )

    # Guardrail: fix invalid status; fill empty fields without changing status
    if result.get("status") not in ("replied", "escalated"):
        result["status"] = "escalated"

    # Always enforce the standard escalation response — never let the LLM freestyle it
    if result["status"] == "escalated":
        result["response"] = FALLBACK_NO_CORPUS
        if not result.get("justification", "").strip():
            result["justification"] = "Escalated due to lack of specific documentation or policy requirement."

    if not result.get("response", "").strip():
        result["response"] = (
            "Thank you for reaching out. Based on our documentation, "
            + (result.get("justification", "") or "a specialist will follow up with you.")
        )
    if not result.get("justification", "").strip():
        result["justification"] = "Response generated from the provided documentation excerpts."

    return result
