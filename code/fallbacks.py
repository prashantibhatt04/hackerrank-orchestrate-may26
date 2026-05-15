# Single source of truth for all fallback messages.
# Import from here — never hardcode fallback strings in agent files.

FALLBACK_NO_CORPUS = (
    "We could not find relevant information in our support "
    "corpus for your issue. Your case is being escalated "
    "to a human agent who will follow up with you."
)

FALLBACK_EMPTY_INPUT = (
    "Your request did not contain enough information for "
    "us to process it. Please resubmit with more details "
    "about your issue, or a human agent will follow up."
)

FALLBACK_VALIDATION_ERROR = (
    "We encountered an issue processing your request. "
    "A specialist will review your case and follow up."
)

FALLBACK_GIBBERISH = (
    "We were unable to understand your request. "
    "A human agent will follow up with you shortly."
)

FALLBACK_OUT_OF_SCOPE = (
    "I am sorry, this request is outside the scope of "
    "what our support team can assist with."
)
