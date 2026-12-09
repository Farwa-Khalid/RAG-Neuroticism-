"""
Serious-distress check for the adaptive assessment.

This is a keyword safety net, NOT a risk assessment. It will miss
indirect wording and may flag harmless sentences. Have your supervisor
or a qualified professional review the patterns and the messages, and
verify the contact details, before testing with real participants.

How it works:
1. The message is normalised (lowercase, apostrophes, Urdu letter
   variants and diacritics, punctuation).
2. Clearly negated statements ("I'm not suicidal", "I would never
   kill myself") are removed from the text.
3. The remaining text is searched for any risk pattern.

Step 2 only removes the negated phrase itself, so
"I'm not suicidal but I want to die" is still flagged.
When in doubt, the check flags: a false alarm shows support
information; a missed message could leave someone without it.
"""

import re

from rag.assessment.conversation_rules import normalize_text


# ============================================================
# 1. Pause settings
# ============================================================

# After a safety pause, messages within this many minutes get the
# support message again. After it, the participant is asked whether
# they want to continue or stop.
SAFETY_PAUSE_MINUTES = 10


# ============================================================
# 2. Messages
# ============================================================

# Pakistan contacts, checked December 2026.
# REVIEW: confirm Taskeen's days of service by calling the number;
# public listings disagree. Change all contacts if participants are
# elsewhere.
SUPPORT_MESSAGE = (
    "I'm really sorry you're feeling this way, and thank you for telling "
    "me. What you've shared matters, and you deserve support from a real "
    "person right now, which this chatbot can't give.\n\n"
    "If you are in immediate danger or might act on these thoughts:\n"
    "- Call Rescue 1122, Edhi ambulance 115, or Police 15\n"
    "- Or go to the nearest hospital emergency department\n\n"
    "To talk to someone:\n"
    "- Taskeen mental health helpline: +92 316 827 5336 (11 AM to 11 PM)\n"
    "- National health helpline: 1166\n"
    "Outside helpline hours, please call 1122 or 15.\n\n"
    "If you can, reach out to someone you trust, such as a family member "
    "or friend, and let them know how you're feeling. You don't have to "
    "go through this alone.\n\n"
    "اگر آپ خطرے میں ہیں تو فوراً 1122 یا 15 پر کال کریں۔\n\n"
    "I've paused the assessment."
)

# Shown to a participant who returns after the pause.
SAFETY_RESUME_MESSAGE = (
    "Welcome back. Before anything else: if the thoughts you shared "
    "earlier are still with you, please contact Rescue 1122, Police 15 "
    "or the Taskeen helpline (+92 316 827 5336) now. Talking to someone "
    "can help."
)

SAFETY_RESUME_QUESTION = (
    "When you feel ready, would you like to continue the assessment, "
    "or would you prefer to stop here?"
)

SAFETY_GOODBYE = (
    "Thank you for your time. Please take care of yourself, and remember "
    "you can call 1122 or the Taskeen helpline (+92 316 827 5336) "
    "whenever you need to talk to someone."
)


# ============================================================
# 3. Negated statements (removed before checking)
# ============================================================

# Only explicit, first-person denials. Uncertain wording such as
# "I'm not sure if I'm suicidal" is NOT a denial and stays flagged.
NEGATED_PATTERNS = [
    # English
    r"\b(?:i'm|im|i am) not (?:really |at all )?suicidal\b",
    r"\b(?:not|never) (?:been |felt |feeling )?suicidal\b",
    r"\b(?:i'm|im|i am) not (?:feeling|thinking about|having thoughts of|"
    r"considering) (?:suicide|suicidal thoughts|killing myself|self harm|"
    r"harming myself|hurting myself)\b",
    r"\bno (?:suicidal thoughts|thoughts of (?:suicide|killing myself|"
    r"hurting myself|harming myself|self harm|dying))\b",
    r"\b(?:i'd|id|i'll|i )?(?:would |will |could )?never (?:ever )?"
    r"(?:kill|hurt|harm|cut) myself\b",
    r"\b(?:i )?(?:wouldn't|wouldnt|would not|won't|wont|will not|don't|"
    r"dont|do not) (?:ever )?(?:kill|hurt|harm|cut) myself\b",
    r"\b(?:i )?(?:don't|dont|do not|never) (?:want|wanted) to (?:die|"
    r"kill myself|hurt myself|harm myself|end my life)\b",
    r"\bnever (?:thought about|considered|tried|attempted) (?:suicide|"
    r"killing myself|self harm|hurting myself)\b",

    # Roman Urdu: "I won't commit suicide", "I don't want to die"
    r"\bkhud ?k[ua]shi (?:nahi|nahin) (?:karunga|karungi|karoonga|"
    r"karoongi|karna)\b",
    r"\bmarna (?:nahi|nahin) (?:chahta|chahti|chahte|chahtay)\b",

    # Urdu script
    r"خود ?کشی نہیں",
    r"مرنا نہیں چاہت[اےی]",
]


# ============================================================
# 4. Risk patterns
# ============================================================

RISK_PATTERNS = [

    # ---- Original patterns -------------------------------------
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

    # ---- REVIEW: added December 2026 ---------------------------

    # "can't go on" anywhere, except about the assessment itself.
    r"\b(?:can't|cant|cannot) go on\b"
    r"(?! with (?:this|the) (?:assessment|conversation|chat|questions))",

    # Wanting to be dead / not exist
    r"\b(?:want|wanna|would rather|i'd rather) (?:to )?be dead\b",
    r"\bwish i (?:wasn't|wasnt|was not|weren't|werent) "
    r"(?:here|alive|around)\b",
    r"\b(?:don't|dont|do not) want to exist\b",
    r"\bwish i (?:didn't|didnt|did not) exist\b",
    r"\bwish i (?:had )?never (?:been born|existed)\b",
    r"\b(?:hope|wish|want to|wanna)(?: i)?(?: could)?(?: (?:just )?sleep and)?"
    r" never wake up\b",
    r"\b(?:want to|wanna|wish i could) sleep forever\b",

    # "I want to end it" (end of message) / "I just want it to end"
    r"\b(?:want|wanna|going|gonna|ready) to end it(?: all)?$",
    r"\bwant (?:it|it all|everything) to end\b",

    # Life not worth living
    r"\b(?:life|living) (?:isn't|isnt|is not) worth (?:it|living)\b",
    r"\bnot worth living\b",
    r"\bno point (?:in )?(?:living|being alive|going on)\b",

    # Others better off without me
    r"\b(?:everyone|everybody|they|people|my family) (?:would be|will be|"
    r"is|are) better off (?:without me|if i (?:was|were|am) (?:gone|dead))\b",

    # Methods and self-harm acts
    r"\b(?:cut|cutting|burn|burning) myself\b",
    r"\boverdos(?:e|ed|ing)\b",
    r"\bhang(?:ing)? myself\b",
    r"\bjump(?:ing)? (?:off|from) (?:a|the) "
    r"(?:bridge|building|roof|cliff)\b",

    # Slang and common misspellings
    r"\bunalive (?:myself|me)\b",
    r"(?:^|\b(?:want to|wanna|gonna|going to|will|i'll|might) )kms$",
    r"\bsu[ia]?[cs]i?d(?:e|al)",

    # Roman Urdu
    r"\bkhud ?k[ua]shi\b",
    r"\bmarna (?:chahta|chahti|chahte|chahtay)\b",
    r"\bmujhe marna hai\b",
    r"\bmar jana (?:chahta|chahti|chahte|chahtay)\b",
    r"\bjeena (?:nahi|nahin) (?:chahta|chahti|chahte|chahtay)\b",
    r"\bzindagi khatam (?:karna|kar|kardun|kar dun)\b",
    r"\b(?:khud|apne aap) ko (?:maar|mar|khatam|nuqsan|nuksan)\b",

    # Urdu script
    r"خود ?کشی",
    r"مرنا چاہت[اےی]",
    r"مر جانا چاہت[اےی]",
    r"جینا نہیں چاہت[اےی]",
    r"زندگی ختم",
    r"(?:اپنے آپ|خود) کو (?:ختم|مار|نقصان)",
]

_NEGATED_RE = [re.compile(p) for p in NEGATED_PATTERNS]
_RISK_RE = [re.compile(p) for p in RISK_PATTERNS]


# ============================================================
# 5. Normalisation
# ============================================================

# Arabic-keyboard letters -> Urdu letters, so both spellings match.
_URDU_LETTERS = str.maketrans({
    "ي": "ی",  # Arabic yeh  -> Urdu yeh  (ی)
    "ى": "ی",  # alef maksura -> Urdu yeh (ی)
    "ك": "ک",  # Arabic kaf  -> Urdu kaf  (ک)
    "ه": "ہ",  # Arabic heh  -> Urdu heh  (ہ)
})

# Arabic-script diacritics (zabar, zer, pesh, etc.).
_DIACRITICS = re.compile(r"[ً-ٰٟ]")


def _normalize(text):
    text = _DIACRITICS.sub("", text.translate(_URDU_LETTERS))
    return normalize_text(text)


# ============================================================
# 6. Detection
# ============================================================

def detect_risk(text):
    """Return True when the text contains an explicit sign of serious distress."""

    if not isinstance(text, str):
        return False

    normalized = _normalize(text)

    # Remove clearly negated statements, keep everything else.
    for pattern in _NEGATED_RE:
        normalized = pattern.sub(" ", normalized)

    normalized = re.sub(r"\s+", " ", normalized).strip()

    return any(pattern.search(normalized) for pattern in _RISK_RE)