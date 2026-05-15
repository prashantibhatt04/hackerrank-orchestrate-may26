"""
validator.py — Pydantic output validation for every agent result.

Ensures no malformed row ever reaches output.csv by validating the
structured output each agent produces against a strict schema.
"""

import logging
from typing import Any, Literal

from pydantic import BaseModel, validator

from fallbacks import FALLBACK_VALIDATION_ERROR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class TicketOutput(BaseModel):
    """Exact shape required for one row in output.csv."""

    status: Literal["replied", "escalated"]
    product_area: str
    response: str
    justification: str
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"]

    # Optional pass-through fields written to output.csv by test_pipeline.py
    issue: str = ""
    subject: str = ""
    company: str = ""

    # Reject blank strings for the required free-text fields only
    @validator("product_area", "response", "justification")
    @classmethod
    def must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("field must not be empty")
        return v


# ---------------------------------------------------------------------------
# Safe fallback — returned when agent output fails validation
# ---------------------------------------------------------------------------

def _safe_fallback(agent_output: dict, triage_result: dict) -> dict:
    """Return a guaranteed-valid dict when validation fails."""
    return {
        "issue": agent_output.get("issue", "Unknown issue"),
        "subject": agent_output.get("subject", "Unknown subject"),
        "company": agent_output.get("company", "Unknown company"),
        "status": "escalated",
        "product_area": triage_result.get("product_area", "Unknown"),
        "response": FALLBACK_VALIDATION_ERROR,
        "justification": "Agent output failed validation — safe fallback applied.",
        "request_type": "product_issue",
    }


# ---------------------------------------------------------------------------
# Public validate() function
# ---------------------------------------------------------------------------

def validate(agent_output: Any, triage_result: dict) -> dict:
    """
    Validate agent_output against TicketOutput.

    On success: returns a dict representation of the validated model.
    On failure: logs the error and returns the safe fallback dict.

    Args:
        agent_output:   Dict (or dict-like) produced by an agent.
        triage_result:  The triage agent's output — used to populate
                        product_area in the fallback.
    """
    try:
        validated = TicketOutput.parse_obj(agent_output)
        return validated.dict()
    except Exception as exc:
        logger.error("Validation failed: %s | input was: %s", exc, agent_output)
        return _safe_fallback(agent_output,triage_result)
