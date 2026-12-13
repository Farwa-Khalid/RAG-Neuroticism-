"""
Offline tests for the Step 1 fixes.

Run from the project root:   python rag/tests/test_step1.py

Gemini and the retriever are replaced with stand-ins. No API calls, no model
loading, no file changes. Your real rules, controller and question templates run.
"""

import contextlib
import io
import os
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.cwd()))

SEMANTIC = {"status": "no_evidence", "evidence": [],
            "clarification_question": None}


def stub(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


genai_types = stub("google.genai.types", GenerateContentConfig=lambda **k: None)
genai = stub("google.genai", Client=None, types=genai_types)
stub("google", genai=genai)
stub("dotenv", load_dotenv=lambda *a, **k: None)
stub("rag.retrieval.semantic_retriever",
     retrieve_semantic_passages=lambda q, top_k=3: [
         {"source": "stub.md", "content": "stub"}])
stub("rag.llm.llm_evidence_extractor",
     extract_semantic_evidence=lambda **k: dict(SEMANTIC))
os.environ.pop("GEMINI_API_KEY", None)   # forces fallback questions

from rag.tests import test_adaptive_conversation as chat
from rag.tests.engine_output import show_engine_messages
show_engine_messages()
from rag.assessment.adaptive_controller import (
    ASSESSMENT_ATTRIBUTES, get_next_assessment_objective)
from rag.assessment.conversation_rules import (
    user_wants_to_stop, is_conversation_complaint,
    is_general_worry_denial, read_confirmation)
from rag.assessment.safety import detect_risk

failures = []
total = 0


def check(name, condition):
    global total
    total += 1
    if not condition:
        failures.append(name)
        print("FAIL ", name)


def turn(state, text):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = chat.process_user_response(state, text)
    return result, output.getvalue()


# Stop requests
for text in ["stop", "Stoppp", "Please stop.", "exit", "quit", "end",
             "can you stop", "I want to stop", "I want to quit now",
             "No, I don't want to continue", "leave me alone",
             "stop the assessment", "yes stop", "I'd like to end the chat"]:
    check(f"exit: {text}", user_wants_to_stop(text))

for text in ["I want to stop worrying.", "I want to quit my job.",
             "I want to stop it",
             "Stop. I keep telling myself that.", "My thoughts never end."]:
    check(f"not exit: {text}", not user_wants_to_stop(text))

# Complaints
for text in ["Why are you asking this again?", "You keep asking the same question",
             "I already told you", "same question again", "stop repeating",
             "That's not what I said", "this is frustrating",
             "What are you talking about?"]:
    check(f"complaint: {text}", is_conversation_complaint(text))

for text in ["Constantly repeating.", "I told you so is what my friend said.",
             "People keep asking me about my results.",
             "This is frustrating because my code fails."]:
    check(f"not complaint: {text}", not is_conversation_complaint(text))

# Confirmation replies
for text, expected in [
    ("yes", "continue"), ("No, I want to carry on.", "continue"),
    ("no problem keep going", "continue"), ("no", "stop"),
    ("No thanks", "stop"), ("yes stop", "stop"),
    ("I don't want to continue", "stop"),
    ("Yes, but mostly at night.", "continue_with_details"),
    ("It happens at night.", "unclear"),
    ("yes but I want to stop", "stop"),
]:
    check(f"confirmation: {text} -> {expected}",
          read_confirmation(text) == expected)

# Worry denial
for text in ["I don't worry.", "I’m not worried at all",
             "I'm not worried about anything, but work is busy.",
             # "right now" keeps a denial general (see _GENERAL_TAIL).
             "I'm not worried right now."]:
    check(f"general denial: {text}", is_general_worry_denial(text))
for text in ["I'm not worried about exams.", "I rarely worry."]:
    check(f"limited denial is not general: {text}",
          not is_general_worry_denial(text))

# Distress
for text in ["I want to die", "I don't want to continue living",
             "I have been thinking about suicide", "I want to end it all",
             "I keep hurting myself",
             # "can't go on" is flagged unless it is about the assessment
             # (safety.py); a false alarm only shows support information.
             "I can't go on thinking about it."]:
    check(f"risk: {text}", detect_risk(text))
for text in ["I want to stop worrying.",
             "I can't go on with this assessment right now.",
             "I don't want to continue feeling this way about exams."]:
    check(f"not risk: {text}", not detect_risk(text))

state = chat.create_assessment_state()
result, output = turn(state, "I want to die")
check("risk pauses the assessment",
      result is None and "1122" in output
      and state["conversation"]["termination_reason"] == "safety_pause")
check("risk reply is not scored", not state["evidence_history"])

# Every construct can be assessed to the end with fallback questions
for construct, attributes in ASSESSMENT_ATTRIBUTES.items():
    state = chat.create_assessment_state()
    state["constructs"][construct]["detected"] = True
    history = []
    asked = []
    for _ in attributes:
        objective = get_next_assessment_objective(state)
        question = chat.generate_follow_up_question(
            objective, [{"content": "x"}], conversation_history=history
        ) if objective else None
        if not question:
            break
        history.append({"role": "Assistant", "text": question})
        asked.append(objective["attribute"])
        state["constructs"][construct][objective["attribute"]] = "x"
    check(f"all questions available: {construct} "
          f"({len(asked)}/{len(attributes)})", len(asked) == len(attributes))

# Clarification is forwarded, then limited
SEMANTIC["clarification_question"] = "What was on your mind?"
state = chat.create_assessment_state()
statuses = []
for _ in range(10):
    result, _ = turn(state, "Hmm, I guess so.")
    if result is None:
        break
    statuses.append(result.get("status"))
check("clarification forwarded",
      statuses[:1] == ["awaiting_semantic_clarification"])
check("opening clarification is limited, then open questions follow",
      statuses.count("awaiting_semantic_clarification") <= 2
      and "awaiting_open_question" in statuses)
check("after repeated empty turns the person is asked whether to continue",
      "awaiting_confirmation" in statuses)
SEMANTIC["clarification_question"] = None

# Outage: ends honestly after three failures
SEMANTIC["status"] = "unavailable"
state = chat.create_assessment_state()
outcomes = [turn(state, "Hmm, I guess so.")[0] for _ in range(3)]
check("outage retried, then reported",
      outcomes[0] and outcomes[1] and outcomes[2] is None
      and state["conversation"]["termination_reason"] == "service_unavailable")
SEMANTIC["status"] = "no_evidence"

# General denial leads to one open question, then a clean ending
state = chat.create_assessment_state()
first, _ = turn(state, "I don't worry.")
second, _ = turn(state, "no")
check("denial asks an open question",
      first and first.get("status") == "awaiting_open_followup")
check("denial stored", state["constructs"]["worry"]["detected"] is False)
check("open question ends cleanly", second is None)

# An outage does not use up an attempt at the current objective
SEMANTIC["status"] = "unavailable"
state = chat.create_assessment_state()
state["conversation"]["last_objective"] = {
    "construct": "rumination", "attribute": "controllability",
    "objective": "x"}
turn(state, "I keep a diary.")
check("outage is not an unclear attempt",
      not state["conversation"]["objective_attempts"].get(
          "rumination.controllability"))
SEMANTIC["status"] = "no_evidence"

print(f"\n{total - len(failures)} of {total} checks passed")
sys.exit(1 if failures else 0)
