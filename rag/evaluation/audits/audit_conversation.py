"""
Offline audit of conversation flow, termination and state handling.

Run from the project root:   python audit_conversation.py

The extractors, retriever and question generator are replaced with
stand-ins, so no model is loaded, no API is called, and no file changes.
FAIL means the current code does not show the expected behaviour.
"""

import contextlib
import importlib.util
import io
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

# Values returned by the stand-ins. Each scenario sets them.
FAKE = {"rules": {}, "semantic": {"status": "ok", "evidence": []}}
QUERIES = []


def stub(name, **functions):
    module = types.ModuleType(name)
    module.__dict__.update(functions)
    sys.modules[name] = module


def fake_retrieve(query, top_k=3):
    QUERIES.append(query)
    return [{"source": "stub.md", "content": "stub"}]


def fake_semantic(**kwargs):
    """Step 2: the chatbot reads meaning only through the semantic extractor,
    so evidence a scenario injects is returned from here."""

    result = dict(FAKE["semantic"])
    injected = [
        {"construct": c, "attribute": a, "value": v, "evidence_state": "known"}
        for c, attributes in FAKE["rules"].items()
        for a, v in attributes.items()
    ]

    if injected and result["status"] != "unavailable":
        result["status"] = "ok"
        result["evidence"] = list(result.get("evidence", [])) + injected

    return result


stub("rag.assessment.evidence_extractor",
     extract_behavioral_evidence=lambda text: FAKE["rules"],
     extract_contextual_answer=lambda text, objective: {})
stub("rag.retrieval.semantic_retriever",
     retrieve_semantic_passages=fake_retrieve)
stub("rag.llm.llm_question_generator",
     generate_follow_up_question=lambda *a, **k: "Stub question?",
         generate_open_question=lambda *a, **k: "Open question?")
stub("rag.llm.llm_intent_classifier",
     classify_user_intent=lambda *a, **k: {"status": "unavailable",
                                           "intent": None})
stub("rag.llm.llm_evidence_extractor",
     extract_semantic_evidence=fake_semantic)

matches = [p for p in ROOT.rglob("test_adaptive_conversation.py")
           if "site-packages" not in p.parts]
if len(matches) != 1:
    sys.exit(f"Expected one test_adaptive_conversation.py, found: {matches}")

spec = importlib.util.spec_from_file_location("chat_under_audit", matches[0])
chat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chat)

from rag.assessment.adaptive_controller import (
    ASSESSMENT_ATTRIBUTES, describe_evidence_objective,
)

OBJECTIVE = {"construct": "worry", "attribute": "controllability",
             "objective": "Determine control."}


def run(text, rules=None, semantic=None, **conversation):
    FAKE["rules"] = rules or {}
    FAKE["semantic"] = semantic or {"status": "ok", "evidence": []}
    state = chat.create_assessment_state()
    state["conversation"].update(conversation)
    with contextlib.redirect_stdout(io.StringIO()):
        result = chat.process_user_response(state, text)
    return result, state


results = []


def check(name, passed, detail=""):
    results.append(passed)
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")


print("\n-- Ordinary answers must not end or pause the assessment --")
for text in [
    "I want to stop worrying but I can't.",
    "Stop overthinking? I wish I could.",
    "My thoughts never leave me alone.",
    "I would like to end this cycle of overthinking.",
    "I don't want to continue feeling this way about exams.",
]:
    check(f"not an exit: {text!r}", not chat.user_wants_to_stop(text))

for text in [
    "I can't stop asking myself what went wrong.",
    "I keep replaying things I never said.",
    "My boss asked 'are you serious' and I replayed it all night.",
]:
    check(f"not a complaint: {text!r}",
          not chat.is_conversation_complaint(text))

for text in ["No, I want to carry on.", "No problem, keep going."]:
    result, _ = run(text, awaiting_continue_confirmation=True)
    check(f"continues after: {text!r}", result is not None)

print("\n-- Worry denial --")
# Only a general denial should be stored. "Not worried about exams" is
# about one topic and must not be recorded as an absence of worry.
result, state = run("I'm not worried about anything, but I keep replaying "
                    "yesterday's argument.")
check("assessment continues to other constructs", result is not None)
check("denial is stored in state",
      state["constructs"]["worry"]["detected"] is False,
      f"(stored: {state['constructs']['worry']['detected']})")

print("\n-- Detected constructs must lead to a follow-up --")
for construct in ["social_evaluation", "negative_self_evaluation",
                  "repetitive_negative_thinking"]:
    result, state = run("example", rules={construct: {"detected": True}})
    check(f"follow-up for {construct}", result is not None,
          f"(reason: {state['conversation'].get('termination_reason')})")

print("\n-- Failures and uncertainty --")
down = {"status": "unavailable", "evidence": []}
result, state = run("I replay it at night.", semantic=down,
                    initial_clarification_attempted=True)
reason = state["conversation"].get("termination_reason")
check("API outage is not reported as 'no construct'",
      reason != "no_construct_detected", f"(reason: {reason})")

unsure = {"status": "ok", "clarification_question": "Can you say more?",
          "evidence": [{"construct": "worry", "attribute": "controllability",
                        "value": "hard", "evidence_state": "uncertain"}]}
state = chat.create_assessment_state()
state["conversation"]["last_objective"] = OBJECTIVE
FAKE["rules"], FAKE["semantic"] = {}, unsure
asked = 0
with contextlib.redirect_stdout(io.StringIO()):
    for _ in range(20):
        result = chat.process_user_response(state, "maybe")
        if not result or result.get("status") != "awaiting_semantic_clarification":
            break
        asked += 1
check("uncertain clarification is limited", asked < 20,
      f"(asked {asked} times in 20 turns)")

bad = {"status": "ok", "evidence": [{"construct": "worry",
       "attribute": "invented", "value": 1, "evidence_state": "known"}]}
try:
    run("example", semantic=bad, last_objective=OBJECTIVE)
    check("invalid LLM attribute does not crash", True)
except ValueError:
    check("invalid LLM attribute does not crash", False,
          "(ValueError; the extractor may already filter this)")

_, state = run("Yes, but mostly at night.",
               awaiting_continue_confirmation=True,
               rules={"worry": {"detected": True}})
check("details given with 'yes' are analysed",
      state["constructs"]["worry"]["detected"] is True)

print("\n-- Retrieval query --")
QUERIES.clear()
run("It was still going round at 3am.",
    rules={"worry": {"detected": True}})
check("query uses the user's words",
      any("3am" in q for q in QUERIES), f"(query: {QUERIES})")

print("\n-- Objective descriptions --")
generic = [f"{c}.{a}" for c, attrs in ASSESSMENT_ATTRIBUTES.items()
           for a in sorted(attrs)
           if describe_evidence_objective(
               {"construct": c, "attribute": a}).startswith("Collect information")]
total = sum(map(len, ASSESSMENT_ATTRIBUTES.values()))
check("every eligible objective has a description", not generic,
      f"({len(generic)} of {total} generic: {generic})")

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")
