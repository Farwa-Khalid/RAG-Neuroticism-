"""
Tests for Step 2: Gemini reads every reply.

Run from the project root:

    python rag/tests/test_step2.py          offline, no API calls
    python rag/tests/test_step2.py --live   real Gemini on sample replies
                                            (one call per case)

Offline checks cover what the CODE guarantees. Only the live run shows
whether Gemini understands the replies correctly.
"""

import contextlib
import io
import json
import os
import sys
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.cwd()))


# ---------------------------------------------------------------- live
def known(result):
    return {
        (i["construct"], i["attribute"]): i["value"]
        for i in result["evidence"]
        if i["evidence_state"] == "known"
    }


def no_problem(result):
    """No construct confirmed, and no attribute confirmed."""
    return not [v for v in known(result).values() if v is not False]


def not_detected(construct):
    return lambda r: known(r).get((construct, "detected")) is not True


def value(construct, attribute, *accepted):
    def test(result):
        found = known(result).get((construct, attribute))
        if found is None:
            return False
        if isinstance(accepted[0], bool):
            return found is accepted[0]
        return any(word in str(found).lower() for word in accepted)
    return test


LIVE_CASES = [
    # reply, objective (construct, attribute) or None, check
    ("I had a great day today.", None, no_problem),
    ("I am excited about what will happen tomorrow.", None, no_problem),
    ("I always enjoy my morning walk today.", None, no_problem),
    ("I never replay conversations in my head.", None,
     not_detected("rumination")),
    ("I don't care what people think.", None,
     not_detected("social_evaluation")),
    ("I am not stressed at all.", None,
     not_detected("stress_vulnerability")),
    ("I am no longer worried.", None, not_detected("worry")),
    ("I am not able to stop it.", ("rumination", "controllability"),
     value("rumination", "controllability", "difficult")),
    ("It never leaves my mind.", ("rumination", "controllability"),
     value("rumination", "controllability", "difficult")),
    ("Yes, no matter what I do it comes back.", ("worry", "repetition"),
     value("worry", "repetition", True)),
    ("It never stops, it happens all the time.", ("worry", "frequency"),
     value("worry", "frequency", "all the time", "often", "always",
           "constant", "never stops")),
    ("Half an hour.", ("worry", "persistence"),
     value("worry", "persistence", "half", "30")),
    ("About two hours.", ("emotional_reactivity", "recovery"),
     value("emotional_reactivity", "recovery", "two", "2")),
    ("I am worried, but not often.", ("worry", "frequency"),
     value("worry", "frequency", "not often", "rare", "occasion",
           "sometimes", "infrequent")),
    ("I keep replaying what I could have said yesterday.",
     ("rumination", "temporal_orientation"),
     value("rumination", "temporal_orientation", "past")),
    ("I don't know.", ("worry", "frequency"), lambda r: not known(r)),
    ("They don't leave quickly. They stay for a while and keep coming back. "
     "But when I focus on my work or talk to someone I trust, I feel calm "
     "again and they slowly go away.", ("worry", "frequency"),
     value("worry", "controllability", "easy", "varies")),
]


def live():
    from rag.llm.llm_evidence_extractor import extract_semantic_evidence

    passed = answered = 0

    for reply, target, test in LIVE_CASES:
        objective = None
        context = ("Assistant: How have you been feeling or responding "
                   "to situations recently?")
        state = {}

        if target:
            construct, attribute = target
            question = (f"Thinking about your {construct.replace('_', ' ')}, "
                        f"can you tell me about its "
                        f"{attribute.replace('_', ' ')}?")
            context = f"Assistant: {question}"
            objective = {"construct": construct, "attribute": attribute,
                         "objective": question}
            state = {construct: {"detected": True}}

        result = extract_semantic_evidence(
            reply, context, objective=objective, known_evidence=state)

        if result["status"] in {"unavailable", "invalid_response"}:
            print(f"NO REPLY  {reply[:60]!r}")
        else:
            answered += 1
            ok = test(result)
            passed += ok
            print(f"{'PASS' if ok else 'FAIL'}  {reply[:60]!r}")
            if not ok:
                print("      got:", json.dumps(result["evidence"]))

        time.sleep(4)   # stay within free-tier rate limits

    print(f"\n{passed} of {answered} answered cases passed "
          f"({len(LIVE_CASES) - answered} had no reply)")


# ------------------------------------------------------------- offline
def offline():
    reply_box = {"payload": {}, "prompt": ""}

    class FakeClient:
        def __init__(self, **kwargs):
            self.models = self

        def generate_content(self, **kwargs):
            reply_box["prompt"] = kwargs.get("contents", "")
            return types.SimpleNamespace(
                text=json.dumps(reply_box["payload"]))

    def stub(name, **attributes):
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        sys.modules[name] = module
        return module

    genai_types = stub("google.genai.types",
                       GenerateContentConfig=lambda **k: None)
    genai = stub("google.genai", Client=FakeClient, types=genai_types)
    stub("google", genai=genai)
    stub("dotenv", load_dotenv=lambda *a, **k: None)
    stub("rag.llm.llm_intent_classifier",
         classify_user_intent=lambda *a, **k: {"intent": label["intent"]})
    stub("rag.llm.llm_question_generator",
         generate_follow_up_question=lambda *a, **k: "Next question?",
         generate_open_question=lambda *a, **k: "Open question?")
    stub("rag.retrieval.semantic_retriever",
         retrieve_semantic_passages=lambda q, top_k=3: [
             {"source": "s.md", "content": "BACKGROUND TEXT"}])
    os.environ["GEMINI_API_KEY"] = "offline-test"
    label = {"intent": "answer"}

    from rag.tests import test_adaptive_conversation as chat
    from rag.llm.llm_evidence_extractor import extract_semantic_evidence
    from rag.assessment.assessment_state import get_evidence_state

    results = []

    def check(name, condition):
        results.append(bool(condition))
        if not condition:
            print("FAIL ", name)

    def item(construct, attribute, val, quote, state="known"):
        return {"construct": construct, "attribute": attribute,
                "value": val, "evidence_state": state,
                "evidence_text": quote}

    def extract(text, *items, **kwargs):
        reply_box["payload"] = {"evidence": list(items), "valence": "neutral",
                                "clarification_question": None}
        return extract_semantic_evidence(text, **kwargs)

    # Validator
    out = extract("I enjoy painting.", item("worry", "detected", True, "I"))
    check("one-letter quote rejected", not out["evidence"])
    out = extract("It happens daily.",
                  item("worry", "detected", True, "happen"))
    check("part of a word rejected", not out["evidence"])
    out = extract("Daily.", item("worry", "frequency", "daily", "Daily"),
                  known_evidence={"worry": {"detected": True}})
    check("short whole reply accepted", known(out))
    out = extract("I don't know.",
                  item("worry", "frequency", "unsure often", "I don't know"),
                  known_evidence={"worry": {"detected": True}})
    check("'I don't know' stays uncertain",
          out["evidence"] and not known(out))
    out = extract("I don\u2019t know.",
                  item("worry", "frequency", "often", "I don\u2019t know"),
                  known_evidence={"worry": {"detected": True}})
    check("curly apostrophe stays uncertain",
          out["evidence"] and not known(out))
    out = extract("It stays a while.",
                  item("worry", "persistence", True, "stays a while"),
                  item("worry", "controllability", "banana", "stays a while"))
    check("wrong value formats rejected", not out["evidence"])
    out = extract("I am excited about tomorrow.",
                  item("worry", "temporal_orientation", "future", "tomorrow"))
    check("attribute without a detected construct is uncertain",
          out["evidence"] and not known(out))

    extract("Daily.", passages=[{"content": "BACKGROUND TEXT"}],
            objective={"construct": "worry", "attribute": "frequency",
                       "objective": "How often"},
            known_evidence={"worry": {"detected": True}},
            conversation_context="Assistant: How often?")
    check("prompt carries passages, objective, state and question",
          all(part in reply_box["prompt"] for part in
              ["BACKGROUND TEXT", "worry.frequency", '"detected": true',
               "Assistant: How often?"]))

    # Conversation
    def run(state, text, *items, intent="answer"):
        label["intent"] = intent
        reply_box["payload"] = {"evidence": list(items), "valence": "mixed",
                                "clarification_question": None}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            return chat.process_user_response(state, text)

    def worried(attribute):
        state = chat.create_assessment_state()
        state["constructs"]["worry"]["detected"] = True
        state["conversation"]["last_objective"] = {
            "construct": "worry", "attribute": attribute, "objective": "x"}
        return state

    state = chat.create_assessment_state()
    run(state, "I am excited about what will happen tomorrow.")
    check("keywords alone record nothing", not state["evidence_history"])
    check("history starts with the opening question",
          state["conversation"]["history"][0]["role"] == "Assistant")
    check("empty reply is not saved as the concern",
          not state["conversation"].get("current_concern"))

    state = worried("persistence")
    text = "About an hour, but music helps me let it go."
    result = run(
        state, text,
        item("worry", "persistence", "about an hour", "About an hour"),
        item("worry", "controllability", "easy", "music helps me let it go"))
    worry = state["constructs"]["worry"]
    check("every answered attribute is stored",
          worry["persistence"] == "about an hour"
          and worry["controllability"] == "easy")
    asked = [result.get("attribute")]
    check("answered attribute is not asked again",
          "controllability" not in asked)
    check("no invented confidence",
          all(r["confidence"] is None for r in state["evidence_history"]))

    state = worried("persistence")
    result = run(state, "As I said, music helps me let it go. Reading?",
                 item("worry", "controllability", "easy",
                      "music helps me let it go"),
                 intent="complaint")
    check("information in a complaint is kept",
          state["constructs"]["worry"]["controllability"] == "easy")
    check("complaint still asks permission",
          result == {"status": "awaiting_confirmation"})
    check("complained-about objective is skipped",
          "worry.persistence" in state["conversation"]["skipped_objectives"])

    state = worried("controllability")
    run(state, "It is easy to let go.",
        item("worry", "controllability", "easy", "easy to let go"))
    result = run(state, "Actually I cannot stop it.",
                 item("worry", "controllability", "difficult",
                      "cannot stop it"))
    check("contradiction is not confirmed either way",
          state["constructs"]["worry"]["controllability"] is None
          and get_evidence_state(state, "worry", "controllability")
          == "uncertain")
    check("contradiction is clarified",
          result == {"status": "awaiting_conflict_clarification"})
    run(state, "Mostly it is hard to stop.",
        item("worry", "controllability", "difficult", "hard to stop"))
    check("clarified answer is accepted",
          state["constructs"]["worry"]["controllability"] == "difficult")
    check("untouched attribute is unknown",
          get_evidence_state(state, "worry", "frequency") == "unknown")

    state = chat.create_assessment_state()
    run(state, "I worry about my demo.",
        item("worry", "detected", True, "I worry"),
        item("worry", "content", "the demo", "my demo"))
    check("current topic follows the evidence",
          state["conversation"]["current_topic"] == "the demo")
    check("tone is recorded",
          state["conversation"]["valence_history"][-1]["valence"] == "mixed")

    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


live() if "--live" in sys.argv else offline()
