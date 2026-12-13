"""
Rules for messages about the conversation itself: stop requests,
complaints, continue/stop replies and general worry denial.

Stop requests and complaints must match the WHOLE message, so an answer
such as "I want to stop worrying" stays an ordinary answer.

These rules handle common wording quickly and without an API call.
Anything they do not recognise is left to the Gemini intent check in
conversation_engine.py. When a rule is unsure, it says "unclear"
instead of guessing, so the meaning-based check (which can also notice
distress) gets to read the message.

A small set of Roman Urdu phrases is included. Urdu script is kept by
normalize_text() but not matched by these rules; Gemini reads it.
"""

import re


# ============================================================
# Normalisation
# ============================================================

# Apostrophe-like characters different keyboards produce.
_APOSTROPHES = "’‘ʼ`´′"
_APOSTROPHE_TABLE = str.maketrans({ch: "'" for ch in _APOSTROPHES})


def normalize_text(text):
    """Lowercase, straighten apostrophes and remove punctuation.

    Letters of every script are kept (e.g. Urdu), so a message is never
    reduced to an empty string just because it is not in English.
    """

    if not isinstance(text, str):
        return ""

    text = text.lower().translate(_APOSTROPHE_TABLE)
    text = re.sub(r"[^\w\s']|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ============================================================
# Shared building blocks
# ============================================================

_LEAD = (
    r"(?:(?:yes|yeah|yep|no|nope|okay|ok|sorry|please|pls|but|ugh|hey|so|"
    r"honestly)\s+)*"
)
_TAIL = (
    r"(?:\s+(?:please|pls|now|thanks|thank you|again|anymore|any more|"
    r"again and again|i'm done|im done))*"
)
_SESSION = r"(?:the|this) (?:assessment|conversation|chat)"

# Negation words used to recognise "I don't want to stop" etc.
_NEGATION = (
    r"(?:not|never|don't|dont|do not|doesn't|doesnt|"
    r"wouldn't|wouldnt|would not|won't|wont|will not)"
)


# ============================================================
# Stop requests
# ============================================================

# NOTE: "end it" and "end this" on their own are deliberately NOT stop
# requests. They can be phrasing of distress, so they are left to the
# meaning-based check (which can recognise distress) instead of being
# answered with "Goodbye".
STOP_PATTERNS = [
    rf"stop+p*(?:\s+(?:it|here|this|{_SESSION}|talking|asking me questions))?",
    rf"(?:exit|quit|end)(?:\s+(?:here|{_SESSION}))?",
    rf"(?:can|could|would) you (?:(?:please|pls) )?stop+p*"
    rf"(?:\s+(?:it|here|this|{_SESSION}|talking|asking me questions))?",
    rf"(?:i want|i wanna|i need|i would like|i'd like|i would rather|"
    rf"i'd rather|let's|lets)(?: to)? "
    rf"(?:stop|quit|exit|leave|end (?:here|now)|end {_SESSION})"
    rf"(?:\s+(?:here|{_SESSION}))?",
    rf"(?:i do not|i don't|i dont) (?:want|wish) to (?:continue|carry on)"
    rf"(?:\s+(?:with )?{_SESSION})?",
    r"leave me alone",
    rf"(?:stop|end) {_SESSION}",

    # Roman Urdu: "stop", "close it", "finish it", "wait/stop".
    r"(?:bas|band|khatam) (?:karo|kardo|kar do|karein|karen)",
    r"ruk jao",
]

# ============================================================
# Complaints about the conversation
# ============================================================

COMPLAINT_PATTERNS = [
    r"why (?:are you|you're|youre) (?:asking|repeating|saying)(?: me)?"
    r"(?: (?:this|that|these|(?:the )?same(?: thing| question)?))?",
    r"(?:you are|you're|youre) (?:asking|repeating|saying)(?: me)? "
    r"(?:the )?same (?:thing|question)",
    r"(?:why )?(?:do )?you (?:keep|continuously|continously|continusly|"
    r"constantly|repeatedly) (?:asking|repeating|saying)(?: me)?"
    r"(?: (?:this|that|(?:the )?same(?: thing| question)?))?",
    r"(?:(?:keep|continuously|continously|continusly|constantly|repeatedly) )?"
    r"(?:asking|repeating|saying)(?: me)?(?: the)? same question",
    r"(?:this is )?(?:the )?same question",
    r"asking(?: me)?(?: the)? same (?:thing|question)",
    r"stop (?:asking|repeating|saying)(?: me)?"
    r"(?: (?:this|that|(?:the )?same(?: thing| question)?))?",
    r"i (?:have )?(?:already )?(?:told|answered)(?: you)?(?: this| that)?"
    r"(?: question)?(?: already)?",
    r"(?:i )?already answered(?: this| that)?(?: question)?",
    r"i never said (?:this|that)",
    r"i (?:didn't|didnt|did not) say (?:this|that)",
    r"when did i (?:tell you|say)(?: this| that)?",
    r"that(?:'s|s| is) not what i said",
    r"what are you talking about",
    r"are you serious",
    r"(?:these are )?useless questions",
    r"(?:this is )?(?:too |so )?frustrating",
    r"(?:i'm|im|i am) (?:over|done with) this",
]

# Wraps each pattern with optional polite words at the start 
# (_LEAD: "ok", "sorry", "please"…) 
# and end (_TAIL: "now", "thanks", "I'm done"…)

def _compile_whole_message(patterns):
    return [
        re.compile(rf"{_LEAD}(?:{pattern}){_TAIL}")
        for pattern in patterns
    ]


_STOP_RE = _compile_whole_message(STOP_PATTERNS)
_COMPLAINT_RE = _compile_whole_message(COMPLAINT_PATTERNS)

# Normalises, then fullmatch against any pattern	
def _is_whole_message(text, compiled_patterns):
    normalized = normalize_text(text)
    return any(
        pattern.fullmatch(normalized)
        for pattern in compiled_patterns
    )


def user_wants_to_stop(text):
    """True when the whole message is a request to end the session."""

    return _is_whole_message(text, _STOP_RE)


def is_conversation_complaint(text):
    """True when the whole message complains about the chatbot."""

    return _is_whole_message(text, _COMPLAINT_RE)


# ============================================================
# Replies to "continue or stop?"
# ============================================================

# Replies that only say "continue" and carry no further information.
_PURE_CONTINUE_RE = re.compile(
    r"(?:(?:yes|yeah|yep|sure|okay|ok|no|nope|no problem|please|i want to|"
    r"i would like to|i'd like to|lets|let's|we can|continue|carry on|"
    r"keep going|go on|go ahead|the assessment|with the assessment|thanks|"
    r"thank you|haan|han|ji|jee|ji haan|jari rakho|chalo)(?:\s+|$))+"
)

_PLAIN_NO_RE = re.compile(
    r"(?:no|nope|no thanks|no thank you|not now|"
    r"(?:i )?(?:would |'d )?rather not(?: continue)?|"
    r"nahi|nahin|nai|nahi shukriya)"
)

# "... want to stop" at the end of the message. Group 1 captures the
# words before "want", so a negation there can be checked.
_ENDS_WITH_STOP_RE = re.compile(
    r"(?:^|(.*?)\s)(?:want|like|rather|need) (?:to )?(?:stop|quit|end)"
    r"(?: now| here)?$"
)

_DONT_WANT_TO_CONTINUE_RE = re.compile(
    r"\b(?:don't|dont|do not) (?:want|wish) to "
    r"(?:continue|carry on|keep going|go on)$"
)

# "I don't want to stop" (nothing else) means: keep going.
_NEGATED_STOP_ONLY_RE = re.compile(
    rf"{_LEAD}(?:i )?{_NEGATION} (?:really )?(?:want|wish|need) to "
    r"(?:stop|quit|end)(?: now| here| yet)?"
    rf"{_TAIL}"
)

# "can't go on", "can't take this", "can't do this anymore" ...
# These may express distress, so they are never read as "continue".
_CANNOT_GO_ON_RE = re.compile(
    r"\b(?:can't|cant|cannot|can not|couldn't|couldnt|won't|wont)\s+"
    r"(?:\w+\s+)?(?:go on|continue|carry on|keep going|take|do this|"
    r"handle|cope|deal)\b"
)

_STARTS_WITH_YES_RE = re.compile(
    r"(?:yes|yeah|yep|sure|okay|ok|haan|han|ji)\b"
)

_ASKS_TO_CONTINUE_RE = re.compile(
    r"\b(?:continue|carry on|keep going|go on|jari rakho)\b"
)

_ANY_NEGATION_RE = re.compile(r"\b(?:not|don't|dont|never|can't|cant)\b")

# "yes but not today", "ok, later": agreeing in words while putting it off.
_PUT_OFF_RE = re.compile(
    r"\b(?:not (?:now|today|tonight|yet|right now)|later|tomorrow|"
    r"another time|some other time|another day)\b"
)


def _ends_with_stop_request(normalized):
    """'... want to stop' at the end, unless the want is negated."""

    match = _ENDS_WITH_STOP_RE.search(normalized)

    if not match:
        return False

    before = match.group(1) or ""

    # "I don't want to stop", "I would not like to stop" ...
    return not re.search(rf"\b{_NEGATION}(?: \w+)?$", before)


def read_confirmation(text):
    """
    Interpret a reply to "continue or stop?".

    Returns "stop", "continue", "continue_with_details" or "unclear".
    """

    normalized = normalize_text(text)

    # "I don't want to stop" on its own: keep going.
    if _NEGATED_STOP_ONLY_RE.fullmatch(normalized):
        return "continue"

    if (
        user_wants_to_stop(text)
        or _PLAIN_NO_RE.fullmatch(normalized)
        or _ends_with_stop_request(normalized)
        or _DONT_WANT_TO_CONTINUE_RE.search(normalized)
    ):
        return "stop"

    if _PURE_CONTINUE_RE.fullmatch(normalized):
        return "continue"

    # Possible distress ("yes but I can't go on like this"): let the
    # meaning-based check read it instead of continuing automatically.
    if _CANNOT_GO_ON_RE.search(normalized):
        return "unclear"

    # A "yes" that puts it off ("yes but not today", "ok, later") is not
    # a clear yes: let the meaning-based check read it.
    if _PUT_OFF_RE.search(normalized):
        return "unclear"

    starts_with_yes = _STARTS_WITH_YES_RE.match(normalized)
    asks_to_continue = (
        _ASKS_TO_CONTINUE_RE.search(normalized)
        and not _ANY_NEGATION_RE.search(normalized)
    )

    if starts_with_yes or asks_to_continue:
        return "continue_with_details"

    return "unclear"


# ============================================================
# General worry denial
# ============================================================

# Optional words that keep a denial general ("at all", "these days").
_GENERAL_TAIL = (
    r"(?: (?:at all|really|right now|now|these days|lately|currently|"
    r"anymore|any more|please|thanks|thank you))*"
)

# A denial must end the clause (or be followed by "but ..."), so
# "nothing to worry about with my exams" is about one topic and does
# not count as a general denial.
_CLAUSE_END = r"(?=$| but\b)"

GENERAL_WORRY_DENIAL_PATTERNS = [
    rf"\b(?:not|never) (?:currently )?(?:worried|worrying)(?: about)? "
    rf"anything{_GENERAL_TAIL}{_CLAUSE_END}",
    rf"\bnothing to worry about{_GENERAL_TAIL}{_CLAUSE_END}",
    rf"\bi (?:don't|dont|do not|never) (?:really )?worry"
    rf"(?: about anything)?{_GENERAL_TAIL}{_CLAUSE_END}",
    rf"\bi(?: am|'m|m) not (?:really )?worried"
    rf"(?: about anything)?{_GENERAL_TAIL}{_CLAUSE_END}",
]

_WORRY_DENIAL_RE = [re.compile(p) for p in GENERAL_WORRY_DENIAL_PATTERNS]

# "It's not that I don't worry" / "not like I never worry" reverse the
# denial, so such clauses are ignored.
_DOUBLE_NEGATION_RE = re.compile(
    r"\b(?:not that|not like|isn't that|isnt that|is not that|"
    r"doesn't mean|doesnt mean|does not mean)\b"
)


def is_general_worry_denial(text):
    """
    True only for a denial of worry in general.

    "I'm not worried about exams" is about one topic, so it is not
    recorded as an absence of worry.
    """

    # Keep sentence breaks as boundaries.
    clauses = re.split(r"[.,;!?]+", text or "")

    for clause in clauses:

        normalized = normalize_text(clause)

        if _DOUBLE_NEGATION_RE.search(normalized):
            continue

        if any(pattern.search(normalized) for pattern in _WORRY_DENIAL_RE):
            return True

    return False