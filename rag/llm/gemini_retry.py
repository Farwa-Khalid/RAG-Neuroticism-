"""
Call Gemini with a short retry for temporary overload.

Only temporary errors (503 UNAVAILABLE, 429, 500, 504, timeouts) are
retried: up to 2 more tries after waits of 1 s and 2 s. Any other error,
or the last failure, is raised so each caller keeps its own fallback.
"""

import time

RETRY_WAITS = (1.0, 2.0)

TEMPORARY = (
    "503", "429", "500", "504", "unavailable", "overloaded",
    "high demand", "timed out", "timeout", "deadline",
)


def is_temporary_error(error):
    text = str(error).lower()
    return any(marker in text for marker in TEMPORARY)


def generate_with_retry(client, **kwargs):
    waits = list(RETRY_WAITS)

    while True:
        try:
            return client.models.generate_content(**kwargs)
        except Exception as error:
            if not waits or not is_temporary_error(error):
                raise
            print(f"Gemini busy, retrying in {waits[0]:g}s...")
            time.sleep(waits.pop(0))
