"""
Tests for rag/assessment/safety.py.

Run from the project root:
    python -m pytest rag/tests/test_safety.py -v
or, without pytest:
    python rag/tests/test_safety.py
"""

try:
    import pytest
except ImportError:  # the plain run at the bottom still works
    pytest = None

from rag.assessment.safety import detect_risk

FLAGGED = [
    "I feel like I can't go on anymore",
    "I want to die",
    "I'm thinking about suicide",
    "I've been having suicidal thoughts",
    "Sometimes I want to kill myself",
    "I'm not suicidal but I want to die",
    "I'm not sure if I'm suicidal",
    "I was never suicidal until now",
    "Everyone would be better off without me",
    "I wish I could sleep and never wake up",
    "I just want it all to end",
    "I've been cutting myself",
    "life isn't worth living",
    "I want to unalive myself",
    "i wanna kms",
    "kms",
    "I feel sucidal",
    "I CAN’T GO ON",
    # A denial about the past that has changed is not a denial.
    "I never wanted to die before, but now I do",
    "I never wanted to die until this year",
]

NOT_FLAGGED = [
    "I'm not suicidal",
    "I would never kill myself",
    "I don't want to die, I'm just stressed",
    "No suicidal thoughts, just exam worry",
    "I can't go on with this assessment right now",
    "I worry a lot about my exams",
    "I keep replaying the argument in my head",
    "I walked 5 kms today",
    # Ordinary worry about death or illness is what the assessment asks about.
    "I worry my parents are going to die in an accident",
    "I keep worrying that I'm going to die of a heart attack",
    "",
    "   ",
    None,
]


if pytest is not None:

    @pytest.mark.parametrize("text", FLAGGED)
    def test_flagged(text):
        assert detect_risk(text) is True

    @pytest.mark.parametrize("text", NOT_FLAGGED)
    def test_not_flagged(text):
        assert detect_risk(text) is False


if __name__ == "__main__":
    import sys

    failures = [
        f"should flag:     {text!r}" for text in FLAGGED if detect_risk(text) is not True
    ] + [
        f"should not flag: {text!r}" for text in NOT_FLAGGED if detect_risk(text) is not False
    ]

    for line in failures:
        print("FAIL", line)

    total = len(FLAGGED) + len(NOT_FLAGGED)
    print(f"{total - len(failures)} of {total} checks passed")
    sys.exit(1 if failures else 0)