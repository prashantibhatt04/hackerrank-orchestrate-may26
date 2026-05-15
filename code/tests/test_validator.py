"""
test_validator.py — Unit tests for validator.py.
No API calls. Runs instantly.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from validator import validate, TicketOutput

# A reusable triage dict used to populate fallback product_area
SAMPLE_TRIAGE = {"product_area": "account_management", "request_type": "product_issue"}


def _valid_output(**overrides):
    """Return a fully valid agent output dict, with optional overrides."""
    base = {
        "status": "replied",
        "product_area": "account_management",
        "response": "Here is how to reset your password.",
        "justification": "Found relevant documentation in the corpus.",
        "request_type": "product_issue",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Happy-path
# ---------------------------------------------------------------------------

def test_valid_output_passes_validation():
    """A fully correct output dict is returned unchanged."""
    output = _valid_output()
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "replied"
    assert result["product_area"] == "account_management"
    assert result["request_type"] == "product_issue"


def test_valid_escalated_output_passes():
    """Escalated status with all correct fields also passes."""
    output = _valid_output(status="escalated")
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "escalated"


# ---------------------------------------------------------------------------
# Field-missing cases → safe fallback
# ---------------------------------------------------------------------------

def test_missing_status_returns_fallback():
    """Missing 'status' field causes fallback."""
    output = _valid_output()
    del output["status"]
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "escalated"
    assert "fallback" in result["justification"].lower()


def test_missing_response_returns_fallback():
    """Missing 'response' field causes fallback."""
    output = _valid_output()
    del output["response"]
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "escalated"


def test_missing_justification_returns_fallback():
    """Missing 'justification' field causes fallback."""
    output = _valid_output()
    del output["justification"]
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "escalated"


# ---------------------------------------------------------------------------
# Wrong enum values → safe fallback
# ---------------------------------------------------------------------------

def test_wrong_status_value_returns_fallback():
    """status='pending' is not in Literal['replied','escalated'] → fallback."""
    output = _valid_output(status="pending")
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "escalated"
    assert "fallback" in result["justification"].lower()


def test_wrong_request_type_returns_fallback():
    """request_type='other' is not an allowed value → fallback."""
    output = _valid_output(request_type="other")
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "escalated"


# ---------------------------------------------------------------------------
# Empty string fields → safe fallback
# ---------------------------------------------------------------------------

def test_empty_response_returns_fallback():
    """An empty string for 'response' is rejected."""
    output = _valid_output(response="")
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "escalated"


def test_empty_justification_returns_fallback():
    """An empty string for 'justification' is rejected."""
    output = _valid_output(justification="")
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "escalated"


def test_whitespace_only_response_returns_fallback():
    """A whitespace-only 'response' is treated as empty → fallback."""
    output = _valid_output(response="   ")
    result = validate(output, SAMPLE_TRIAGE)
    assert result["status"] == "escalated"


# ---------------------------------------------------------------------------
# Fallback preserves triage product_area
# ---------------------------------------------------------------------------

def test_fallback_uses_triage_product_area():
    """Safe fallback populates product_area from triage_result."""
    triage = {"product_area": "billing_support"}
    output = _valid_output(status="bad_value")
    result = validate(output, triage)
    assert result["product_area"] == "billing_support"
