"""
Rules for messages about the conversation itself: stop requests,
complaints, continue/stop replies and general worry denial.

Stop requests and complaints must match the WHOLE message, so an answer
such as "I want to stop worrying" stays an ordinary answer.
"""

import re


def normalize_text(text):
    """Lowercase, straighten apostrophes and remove punctuation."""

    if not isinstance(text, str):
        return ""

    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_LEAD = (
    r"(?:(?:yes|yeah|yep|no|nope|okay|ok|sorry|please|pls|but|ugh|hey|so|"
    r"honestly)\s+)*"
)
_TAIL = (
    r"(?:\s+(?:please|pls|now|thanks|thank you|again|anymore|any more|"
    r"again and again|i'm done|im done))*"
)
_SESSION = r"(?:the|this) (?:assessment|conversation|chat)"

STOP_PATTERNS = [
    rf"stop+p*(?:\s+(?:it|here|this|{_SESSION}|talking|asking me questions))?",
    rf"(?:exit|quit|end)(?:\s+(?:here|{_SESSION}))?",
    rf"(?:can|could|would) you (?:(?:please|pls) )?stop+p*"
    rf"(?:\s+(?:it|here|this|{_SESSION}|talking|asking me questions))?",
    rf"(?:i want|i wanna|i need|i would like|i'd like|i would rather|"
    rf"i'd rather|let's|lets)(?: to)? (?:stop|quit|exit|leave|end {_SESSION})"
    rf"(?:\s+(?:here|{_SESSION}))?",
    rf"(?:i do not|i don't|i dont) (?:want|wish) to (?:continue|carry on)"
    rf"(?:\s+(?:with )?{_SESSION})?",
    r"leave me alone",
    rf"(?:stop|end) {_SESSION}",
]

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


def _is_whole_message(text, patterns):
    normalized = normalize_text(text)
    return any(
        re.fullmatch(rf"{_LEAD}(?:{pattern}){_TAIL}", normalized)
        for pattern in patterns
    )


def user_wants_to_stop(text):
    """True when the whole message is a request to end the session."""

    return _is_whole_message(text, STOP_PATTERNS)


def is_conversation_complaint(text):
    """True when the whole message complains about the chatbot."""

    return _is_whole_message(text, COMPLAINT_PATTERNS)


# Replies that only say "continue" and carry no further information.
_PURE_CONTINUE = (
    r"(?:(?:yes|yeah|yep|sure|okay|ok|no|nope|no problem|please|i want to|"
    r"i would like to|i'd like to|lets|let's|we can|continue|carry on|"
    r"keep going|go on|go ahead|the assessment|with the assessment|thanks|"
    r"thank you)(?:\s+|$))+"
)


def read_confirmation(text):
    """
    Interpret a reply to "continue or stop?".

    Returns "stop", "continue", "continue_with_details" or "unclear".
    """

    normalized = normalize_text(text)

    if user_wants_to_stop(text) or re.fullmatch(
        r"(?:no|nope|no thanks|no thank you|not now|"
        r"(?:i )?(?:would |'d )?rather not(?: continue)?)",
        normalized,
    ) or re.search(
        r"\b(?:want|like|rather|need) (?:to )?(?:stop|quit|end)(?: now| here)?$",
        normalized,
    ) or re.search(
        r"\b(?:don't|dont|do not) (?:want|wish) to "
        r"(?:continue|carry on|keep going|go on)$",
        normalized,
    ):
        return "stop"

    if re.fullmatch(_PURE_CONTINUE, normalized):
        return "continue"

    starts_with_yes = re.match(r"(?:yes|yeah|yep|sure|okay|ok)\b", normalized)
    asks_to_continue = re.search(
        r"\b(?:continue|carry on|keep going|go on)\b", normalized
    ) and not re.search(r"\b(?:not|don't|dont|never|can't|cant)\b", normalized)

    if starts_with_yes or asks_to_continue:
        return "continue_with_details"

    return "unclear"


GENERAL_WORRY_DENIAL_PATTERNS = [
    r"\b(?:not|never) (?:currently )?(?:worried|worrying)(?: about)? anything\b",
    r"\bnothing to worry about\b",
    r"\bi (?:don't|dont|do not|never) worry(?: at all)?(?=$| but\b)",
    r"\bi(?: am|'m|m) not worried(?: at all)?(?=$| but\b)",
]


def is_general_worry_denial(text):
    """
    True only for a denial of worry in general.

    "I'm not worried about exams" is about one topic, so it is not
    recorded as an absence of worry.
    """

    # Keep sentence breaks as boundaries.
    clauses = re.split(r"[.,;!?]+", text or "")

    return any(
        re.search(pattern, normalize_text(clause))
        for clause in clauses
        for pattern in GENERAL_WORRY_DENIAL_PATTERNS
    )
