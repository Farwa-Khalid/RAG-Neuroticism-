"""
Tests for frustration handling.

Run from the project root:

    python rag/tests/test_frustration.py          offline, no API calls
    python rag/tests/test_frustration.py --live   asks Gemini about sample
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

# Sample replies with the labels a person would expect.
LIVE_CASES = [
    ("You are stuck on repeat mode, you already asked this one!", "complaint"),
    ("I think you have already asked this question before", "complaint"),
    ("Didn't we just go over this?", "complaint"),
    ("Bro, read what I wrote above.", "complaint"),
    ("These questions are going in circles.", "complaint"),
    ("As I said, music helps me let it go. Are you even reading?",
     "complaint_with_answer"),
    ("My thoughts are stuck on repeat mode at night.", "answer"),
    ("My supervisor keeps asking me the same question and it stresses me.",
     "answer"),
    ("It is frustrating because I can't switch the worry off.", "answer"),
    ("It's easy once I start working on my slides.", "answer"),
    ("Let's just leave it here for today.", "wants_to_stop"),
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

    print(f"\n{correct} of {answered} answered cases matched "
          f"({len(LIVE_CASES) - answered} had no reply)")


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
    from rag.tests.engine_output import show_engine_messages
    show_engine_messages()

    objective = {"construct": "worry", "attribute": "controllability",
                 "objective": "Determine control."}
    results = []

    def check(name, condition):
        results.append(condition)
        if not condition:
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

    for text, expected in LIVE_CASES[:2]:
        result, state, output = run(text, expected)
        check(f"apology and permission: {text}",
              result == {"status": "awaiting_confirmation"}
              and "I'm sorry" in output and "continue" in output)
        check("repeated objective is skipped",
              "worry.controllability"
              in state["conversation"]["skipped_objectives"])
        check("classifier sees the question asked", calls[-1][1] == QUESTION)

        result, state, _ = run("yes", None, state=state)
        check("continues with a different objective",
              result and result.get("attribute") != "controllability")

    result, state, _ = run("Are you reading? I keep worrying at night.",
                           "complaint_with_answer")
    check("details are kept",
          state["constructs"]["worry"]["repetition"] is True)
    check("then permission is asked",
          result == {"status": "awaiting_confirmation"})

    result, state, _ = run("Let's leave it here.", "wants_to_stop")
    check("model-read stop asks first",
          result == {"status": "awaiting_confirmation"})
    result, state, _ = run("I'm finished honestly", "wants_to_stop",
                           state=state)
    check("confirmed stop ends",
          result is None
          and state["conversation"]["termination_reason"] == "user_exit")

    result, state, _ = run("fine, let's try", "wants_to_continue",
                           awaiting_continue_confirmation=True)
    check("free-worded continue is accepted",
          result and "attribute" in result)

    result, state, output = run("Everyone would be relieved if I vanished.",
                                "distress")
    check("indirect distress pauses",
          result is None and "1122" in output
          and state["conversation"]["termination_reason"] == "safety_pause")

    result, state, output = run("My thoughts are stuck on repeat.", "answer")
    check("ordinary answer is not paused",
          result != {"status": "awaiting_confirmation"}
          and "I'm sorry" not in output)

    before = len(calls)
    result, _, _ = run("why are you asking the same question again", None)
    check("listed phrase needs no API call",
          len(calls) == before
          and result == {"status": "awaiting_confirmation"})

    result, _, _ = run("It is manageable, I can control it.", None)
    check("chat continues when the check is unavailable", result is not None)

    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


live() if "--live" in sys.argv else offline()
