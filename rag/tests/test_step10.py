"""
Tests for "nothing bothering me" replies read by meaning (Step 10).

Run from the project root:

    python rag/tests/test_step10.py          offline, no API calls
    python rag/tests/test_step10.py --live   asks Gemini about sample
                                                  replies (one call each)

The offline run checks what the chatbot DOES with each label.
Only the live run shows how well Gemini chooses the label.
"""

import contextlib
import io
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.cwd()))

QUESTION = ("When these presentation worries are on your mind, how easy or "
            "difficult is it for you to stop them once they begin?")

LIVE_CASES = [
    ("There is nothing bothering me", "no_concerns"),
    ("Nothing to worry about", "no_concerns"),
    ("I'm all good, nothing on my mind", "no_concerns"),
    ("Honestly I have nothing to add", "no_concerns"),
    ("I keep worrying at night about exams", "answer"),
    ("Nothing helps when I start worrying", "answer"),
    ("Why do you keep asking the same thing?", "complaint"),
]


def live():
    from rag.llm.llm_intent_classifier import classify_user_intent

    correct = answered = 0
    for text, expected in LIVE_CASES:
        result = classify_user_intent(text, QUESTION)
        if result["status"] != "ok":
            print(f"NO REPLY  {text!r}")
            continue
        answered += 1
        matched = result["intent"] == expected
        correct += matched
        print(f"{'MATCH' if matched else 'MISS '}  {text!r}  "
              f"expected {expected}, got {result['intent']}")
    print(f"\n{correct} of {answered} answered cases matched")


def offline():
    label = {"intent": "answer"}
    calls = []

    def stub(name, **attributes):
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        sys.modules[name] = module

    def classify(text, question):
        calls.append((text, question))
        return {"status": "ok" if label["intent"] else "unavailable",
                "intent": label["intent"]}

    stub("rag.llm.llm_intent_classifier", classify_user_intent=classify)
    def extract(user_response, **kwargs):
        evidence = []

        if "keep worrying at night" in user_response:
            evidence = [{"construct": "worry", "attribute": "repetition",
                         "value": True, "evidence_state": "known"}]

        return {"status": "ok" if evidence else "no_evidence",
                "evidence": evidence, "clarification_question": None}

    stub("rag.llm.llm_evidence_extractor", extract_semantic_evidence=extract)
    stub("rag.llm.llm_question_generator",
         generate_follow_up_question=lambda *a, **k: "Next question?",
         generate_open_question=lambda *a, **k: "Open question?")
    stub("rag.retrieval.semantic_retriever",
         retrieve_semantic_passages=lambda q, top_k=3: [{"source": "s"}])

    from rag.tests import test_adaptive_conversation as chat

    objective = {"construct": "worry", "attribute": "controllability",
                 "objective": "Determine control."}
    results = []

    def check(name, condition):
        results.append(bool(condition))
        if not bool(condition):
            print("FAIL ", name)

    def run(text, intent, state=None, **conversation):
        label["intent"] = intent
        if state is None:
            state = chat.create_assessment_state()
            state["constructs"]["worry"]["detected"] = True
            state["conversation"].update(
                last_objective=objective,
                history=[{"role": "Assistant", "text": QUESTION}])
        state["conversation"].update(conversation)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = chat.process_user_response(state, text)
        return result, state, output.getvalue()

    # 1. Unlisted wording, current objective is worry: recorded as a denial.
    fresh = chat.create_assessment_state()
    result, state, _ = run("There is nothing bothering me", "no_concerns",
                           state=fresh)
    check("no_concerns records worry denial",
          state["constructs"]["worry"].get("detected") is False)

    # 2. Same words after the open follow-up end the session.
    result, state, _ = run("Honestly I have nothing to add", "no_concerns",
                           awaiting_open_followup=True)
    check("no_concerns after open follow-up ends",
          result is None
          and state["conversation"].get("termination_reason"))

    # 3. Gemini unavailable: old behaviour (chat continues).
    result, state, _ = run("There is nothing bothering me", None,
                           awaiting_open_followup=True)
    check("unavailable check keeps chatting", result is not None)

    # 4. An ordinary answer after the open follow-up is not ended.
    result, state, _ = run("Exams make me tense", "answer",
                           awaiting_open_followup=True)
    check("answer after open follow-up continues",
          result is not None
          and not state["conversation"].get("termination_reason"))

    # 5. Listed phrase still works the same way.
    fresh = chat.create_assessment_state()
    result, state, _ = run("Nothing to worry about", "no_concerns",
                           state=fresh)
    check("listed phrase still recorded",
          state["constructs"]["worry"].get("detected") is False)

    # 6. no_concerns never creates other evidence.
    result, state, _ = run("There is nothing bothering me", "no_concerns")
    others = [c for c in state["constructs"]
              if c != "worry" and any(
                  v is True for k, v in state["constructs"][c].items()
                  if k != "detected")]
    check("no other construct gets evidence", not others)

    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


live() if "--live" in sys.argv else offline()
