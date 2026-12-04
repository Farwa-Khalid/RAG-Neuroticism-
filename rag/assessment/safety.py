"""
Serious-distress check for the adaptive assessment.

This is a keyword safety net, NOT a risk assessment. It will miss
indirect wording and may flag harmless sentences. Have your supervisor
or a qualified professional review the patterns and the message, and
verify the contact details, before testing with real participants.
"""

import re

RISK_PATTERNS = [
    r"\bsuicid",
    r"\bkill(?:ing)? myself\b",
    r"\b(?:end|ending|take|taking) my (?:own )?life\b",
    r"\bend(?:ing)? it all\b",
    r"\b(?:want|wanted|wish|going) to die\b",
    r"\bwanna die\b",
    r"\bwish i (?:was|were) dead\b",
    r"\bbetter off (?:dead|without me)\b",
    r"\b(?:hurt|hurting|harm|harming) myself\b",
    r"\bself harm",
    r"\b(?:don't|dont|do not) want to "
    r"(?:live|be alive|be here anymore|continue living|go on living|wake up)\b",
    r"\bno reason to (?:live|go on)\b",
    r"\b(?:can't|cant|cannot) go on(?: anymore| any more| like this)?$",
]

# Pakistan contacts, checked December 2026. Verify before use and change
# them if participants are elsewhere.
SUPPORT_MESSAGE = (
    "I'm really sorry you're going through this. What you've shared matters, "
    "and this chatbot isn't able to give the support you deserve.\n\n"
    "If you might be in immediate danger, call Rescue 1122 or Police 15, "
    "or go to the nearest hospital emergency department.\n"
    "To talk to someone: Taskeen helpline +92 316 827 5336 "
    "(Monday to Saturday, 11 AM to 11 PM).\n\n"
    "Please also tell someone you trust how you are feeling, "
    "and ask them to stay with you.\n"
    "I am pausing the assessment here."
)


def detect_risk(text):
    """Return True when the text contains an explicit sign of serious distress."""

    if not isinstance(text, str):
        return False

    normalized = text.lower().replace("’", "'").replace("-", " ")
    normalized = re.sub(r"[^a-z0-9\s']", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    return any(re.search(pattern, normalized) for pattern in RISK_PATTERNS)
