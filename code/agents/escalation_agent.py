"""
agents/escalation_agent.py — Agent 2: write a professional escalation message.

Called when triage decides routing_decision == "escalate". Produces a short,
empathetic message to the customer and a justification for the escalation.
"""

import llm_client
from fallbacks import FALLBACK_NO_CORPUS

# ---------------------------------------------------------------------------
# Structured-output schema (used by OpenAI; ignored by Ollama)
# ---------------------------------------------------------------------------

_ESCALATION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "escalation_output",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["escalated"],
                },
                "response": {
                    "type": "string",
                    "description": "Professional escalation message to the customer",
                },
                "justification": {
                    "type": "string",
                    "description": "Why this ticket was escalated",
                },
            },
            "required": ["status", "response", "justification"],
            "additionalProperties": False,
        },
    },
}

_SYSTEM_PROMPT = """\
You are a support escalation agent for HackerRank, Claude, and Visa.
You receive tickets that require human review.

Rules:
1. Write a short, professional, empathetic message to the customer.
2. Acknowledge their issue briefly.
3. Inform them their case is being escalated to a specialist.
4. Never promise specific timelines or outcomes.
5. Never invent policies or make commitments you cannot guarantee.
6. Keep the response under 3 sentences.
7. justification must always be a non-empty string of at least 10 characters \
explaining why this ticket was escalated.
8. If you cannot find relevant information to explain why the case is being escalated, \
use this exact phrase: \
"We could not find relevant information in our support corpus for your issue. \
Your case is being escalated to a human agent who will follow up with you." \
Never invent a reason. Never hallucinate a policy.

Respond with a JSON object with keys: status (always "escalated"), response, justification.\
"""


# ---------------------------------------------------------------------------
# Public run() function
# ---------------------------------------------------------------------------

def run(ticket: dict, triage: dict) -> dict:
    """
    Write an escalation message for a ticket that needs human review.

    Args:
        ticket: Original ticket dict (issue, subject, company).
        triage: Triage output dict from triage_agent.run().

    Returns:
        Dict with keys: status ("escalated"), response, justification.
    """
    # If triage pre-computed a response (e.g. empty/gibberish input), use it
    # directly without an extra LLM call.
    if triage.get("response"):
        return {
            "status":        "escalated",
            "response":      triage["response"],
            "justification": triage.get("routing_reason", "Escalated by triage preprocessing."),
        }

    user_message = (
        f"Company: {triage.get('company', 'Unknown')}\n"
        f"Product area: {triage.get('product_area', 'Unknown')}\n"
        f"Routing reason: {triage.get('routing_reason', '')}\n"
        f"Customer issue:\n{ticket.get('issue', '')[:500]}"
    )

    return llm_client.chat(
        messages=[{"role": "user", "content": user_message}],
        system_prompt=_SYSTEM_PROMPT,
        response_schema=_ESCALATION_SCHEMA,
    )
