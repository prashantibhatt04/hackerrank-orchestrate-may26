"""
llm_client.py — Unified LLM interface supporting OpenAI and local Ollama models.

Set USE_LOCAL_MODEL=true in .env to route all calls through a local Ollama
instance instead of the OpenAI API. Structured outputs use response_format
json_schema on OpenAI; on Ollama a JSON instruction is appended to the system
prompt and the response is parsed with json.loads(), retried once on failure.
"""

import json
import os
import time
import urllib.error
import urllib.request

from openai import OpenAI, RateLimitError

# ---------------------------------------------------------------------------
# Configuration — read once at import time
# ---------------------------------------------------------------------------

USE_LOCAL_MODEL: bool = os.getenv("USE_LOCAL_MODEL", "false").lower() == "true"
LOCAL_MODEL_NAME: str = os.getenv("LOCAL_MODEL_NAME", "qwen2.5-coder:32b")
OPENAI_MODEL: str = "gpt-4o"
OLLAMA_URL: str = "http://localhost:11434/api/chat"

# Appended to the system prompt for Ollama since it has no structured-output API
_JSON_INSTRUCTION = (
    "Return only valid JSON object. Do not include any preamble or markdown formatting."
    "No explanation, no markdown code blocks."
)


# ---------------------------------------------------------------------------
# Internal: Ollama path
# ---------------------------------------------------------------------------

def _strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers that some models emit."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # Drop the opening fence line and the closing fence line
        inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
        text = "\n".join(inner).strip()
    return text


def _ollama_chat(messages: list[dict], system_prompt: str) -> dict:
    """POST to local Ollama API and parse the JSON response. Retries once."""
    full_system = f"{system_prompt}\n\n{_JSON_INSTRUCTION}"
    payload = {
        "model": LOCAL_MODEL_NAME,
        "stream": False,
        "messages": [{"role": "system", "content": full_system}] + messages,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
    )

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req) as resp:
                body = json.loads(resp.read())
            raw = body["message"]["content"]
            return json.loads(_strip_markdown_fences(raw))
        except json.JSONDecodeError as exc:
            last_exc = exc
            # Retry once — maybe the model emitted trailing text after the JSON
            continue
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {OLLAMA_URL}. "
                "Is Ollama running? (ollama serve)"
            ) from exc

    raise ValueError(
        f"Ollama returned non-JSON output after {2} attempts"
    ) from last_exc


# ---------------------------------------------------------------------------
# Internal: OpenAI path
# ---------------------------------------------------------------------------

def _openai_chat(
    messages: list[dict],
    system_prompt: str,
    response_schema: dict | None,
) -> dict:
    """Call OpenAI chat completions with optional structured output.
    Retries up to 3 times with exponential backoff on rate-limit errors.
    """
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    kwargs: dict = {
        "model": OPENAI_MODEL,
        "temperature": 0,
        "messages": [{"role": "system", "content": system_prompt}] + messages,
    }
    if response_schema is not None:
        kwargs["response_format"] = response_schema

    for attempt in range(4):  # 0, 1, 2, 3
        try:
            resp = client.chat.completions.create(**kwargs)
            result = json.loads(resp.choices[0].message.content)
           # time.sleep(60)  # avoid TPM rate limits between requests
            return result
        except RateLimitError:
            if attempt == 3:
                raise
            time.sleep(60)  # wait before retry on rate limit


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chat(
    messages: list[dict],
    system_prompt: str,
    response_schema: dict | None = None,
) -> dict:
    """
    Send messages to the configured LLM and return a parsed dict.

    Args:
        messages:        List of {"role": ..., "content": ...} dicts.
                         Do NOT include the system message — pass it separately.
        system_prompt:   The system instruction string.
        response_schema: OpenAI json_schema response_format dict.
                         Ignored for Ollama (JSON instruction appended instead).

    Returns:
        Parsed dict from the model's JSON response.
    """
    if USE_LOCAL_MODEL:
        return _ollama_chat(messages, system_prompt)
    return _openai_chat(messages, system_prompt, response_schema)
