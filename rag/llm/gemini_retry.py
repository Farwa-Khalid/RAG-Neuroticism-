"""
Call Gemini with a short retry for temporary problems.

Retried (up to 2 more tries, after about 1 s and 2 s):
    - 408, 500, 502, 503, 504 (server busy / temporary failure)
    - 429 rate limit, ONLY if it is a short per-minute limit
    - timeouts and dropped connections

Not retried (raised at once, so the caller's fallback runs quickly):
    - every other error (bad request, invalid API key, permissions ...)
    - 429 daily quota ("per day"): it only resets the next day
    - 429 when Gemini asks to wait longer than MAX_SUGGESTED_WAIT

The status code comes from the SDK's error object, not from searching
the error text, so a number such as "65000" inside a message can never
be mistaken for a 500 error.

Every call also gets a request timeout (REQUEST_TIMEOUT_SECONDS) unless
the caller already set one, so a slow call cannot hang a turn.
"""

import logging
import random
import re
import time

logger = logging.getLogger(__name__)

# Waits before the 2nd and 3rd attempt (seconds).
RETRY_WAITS = (1.0, 2.0)

# Up to this much random time is added to each wait, so several
# users do not all retry at the same moment.
JITTER_SECONDS = 0.5

# If Gemini says "retry in N seconds" and N is larger than this,
# give up straight away instead of keeping the user waiting.
MAX_SUGGESTED_WAIT = 5.0

# Timeout for one Gemini request.
REQUEST_TIMEOUT_SECONDS = 20

TEMPORARY_STATUS_CODES = {408, 429, 500, 502, 503, 504}

# Network-level errors (no HTTP status), recognised by class name so
# this file does not depend on a specific HTTP library.
_NETWORK_ERROR_NAMES = (
    "Timeout", "ConnectError", "ReadError", "WriteError",
    "RemoteProtocolError", "ConnectionError", "NetworkError",
)

# Last-resort text check for errors without a status code.
# Whole words only, so numbers and IDs never match.
_TEMPORARY_TEXT = re.compile(
    r"\b(?:timed out|timeout|deadline exceeded|unavailable|overloaded|"
    r"connection (?:reset|aborted|refused))\b"
)

_DAILY_QUOTA_TEXT = re.compile(r"per ?day", re.IGNORECASE)

_RETRY_DELAY_TEXT = re.compile(
    r"retry_?delay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE
)


# ============================================================
# Error classification
# ============================================================

def _status_code(error):
    """HTTP status code from a google-genai APIError, or None."""

    code = getattr(error, "code", None)

    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _error_text(error):
    details = getattr(error, "details", None)
    return f"{error} {details or ''}"


def suggested_wait(error):
    """Seconds Gemini asked us to wait (429 retryDelay), or None."""

    match = _RETRY_DELAY_TEXT.search(_error_text(error))
    return float(match.group(1)) if match else None


def is_daily_quota_error(error):
    """True for a 429 caused by a per-day quota."""

    return (
        _status_code(error) == 429
        and bool(_DAILY_QUOTA_TEXT.search(_error_text(error)))
    )


def is_temporary_error(error):
    """True when trying again soon has a real chance of succeeding."""

    code = _status_code(error)

    if code is not None:

        if code not in TEMPORARY_STATUS_CODES:
            return False

        if code == 429:

            if is_daily_quota_error(error):
                return False

            wait = suggested_wait(error)

            if wait is not None and wait > MAX_SUGGESTED_WAIT:
                return False

        return True

    # No status code: timeouts and connection problems.
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True

    name = type(error).__name__

    if any(part in name for part in _NETWORK_ERROR_NAMES):
        return True

    return bool(_TEMPORARY_TEXT.search(str(error).lower()))


# ============================================================
# Request timeout
# ============================================================

def _with_timeout(kwargs):
    """
    Add a request timeout to config.http_options unless one is set.

    Works with config=None, a dict, or a GenerateContentConfig.
    If anything about the config is unexpected, kwargs are returned
    unchanged, so the call itself is never broken by this step.
    """

    timeout_ms = int(REQUEST_TIMEOUT_SECONDS * 1000)

    try:
        from google.genai import types

        if "http_options" not in types.GenerateContentConfig.model_fields:
            return kwargs

        config = kwargs.get("config")

        if config is None:
            config = types.GenerateContentConfig(
                http_options=types.HttpOptions(timeout=timeout_ms)
            )

        elif isinstance(config, dict):

            options = config.get("http_options") or config.get("httpOptions")

            if options is None:
                config = {**config, "http_options": {"timeout": timeout_ms}}

            elif isinstance(options, dict) and options.get("timeout") is None:
                key = "http_options" if "http_options" in config else "httpOptions"
                config = {**config, key: {**options, "timeout": timeout_ms}}

        elif isinstance(config, types.GenerateContentConfig):

            options = config.http_options

            if options is None:
                config = config.model_copy(update={
                    "http_options": types.HttpOptions(timeout=timeout_ms)
                })

            elif options.timeout is None:
                config = config.model_copy(update={
                    "http_options": options.model_copy(
                        update={"timeout": timeout_ms}
                    )
                })

        else:
            return kwargs

        return {**kwargs, "config": config}

    except Exception:
        logger.debug("Could not add a request timeout.", exc_info=True)
        return kwargs


# ============================================================
# Safety settings for calls that only read the user's words
# ============================================================

_HARM_CATEGORIES = (
    "HARM_CATEGORY_DANGEROUS_CONTENT",
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
)


def unblocked_safety_settings():
    """
    Safety settings that turn Gemini's content blocking off.

    For calls that only label or analyse what the user wrote (intent
    check, evidence extraction). A message about self-harm or abuse is
    exactly the one that must not be blocked, otherwise it would be
    treated as a technical failure. Their output is JSON that the code
    validates, never shown to the user as written.

    Returns [] if the installed SDK has no such settings, so the call
    still works.
    """

    try:
        from google.genai import types

        return [
            types.SafetySetting(
                category=getattr(types.HarmCategory, name),
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            )
            for name in _HARM_CATEGORIES
            if hasattr(types.HarmCategory, name)
        ]

    except Exception:
        logger.debug("Safety settings are unavailable.", exc_info=True)
        return []


# ============================================================
# Main function
# ============================================================

def generate_with_retry(client, **kwargs):
    """
    Call client.models.generate_content(**kwargs), retrying temporary
    errors. The last error is raised, so each caller keeps its own
    fallback.
    """

    kwargs = _with_timeout(kwargs)
    waits = list(RETRY_WAITS)
    attempt = 1

    while True:

        try:
            return client.models.generate_content(**kwargs)

        except Exception as error:

            if not waits or not is_temporary_error(error):
                raise

            wait = waits.pop(0)

            # Respect a short delay suggested by Gemini.
            suggested = suggested_wait(error)

            if suggested is not None:
                wait = max(wait, suggested)

            wait += random.uniform(0, JITTER_SECONDS)

            logger.warning(
                "Gemini attempt %d failed (%s). Retrying in %.1fs.",
                attempt,
                _status_code(error) or type(error).__name__,
                wait,
            )

            time.sleep(wait)
            attempt += 1