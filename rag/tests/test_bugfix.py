"""
Offline tests for the two baseline bug fixes.

Run from the project root:

    python rag/tests/test_bugfix.py          offline (checks the code guard)
    python rag/tests/test_bugfix.py --live   real Gemini on the bug cases

Bug 1: hedged or self-contradicting answers were stored as KNOWN.
Bug 2: one ordinary bad event was read as a behavioural pattern.

The code guard for bug 1 is tested offline. Bug 2 is fixed in the prompt,
so only the live run shows whether Gemini now behaves.
"""

import json
import os
import sys
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.cwd()))

REPLY = {"text": "{}"}


class FakeClient:
    def __init__(self, **kwargs):
        self.models = self

    def generate_content(self, **kwargs):
        return types.SimpleNamespace(text=REPLY["text"])


def stub(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


def live():
    from rag.llm.llm_evidence_extractor import extract_semantic_evidence
    from rag.assessment.adaptive_controller import describe_evidence_objective

    cases = [
        ("Sometimes I can stop it, sometimes I really can't.",
         "worry.controllability", "not known"),
        ("I guess I sometimes avoid those situations.",
         "social_evaluation.avoidance", "not known"),
        ("Maybe, I'm not sure how often.", "worry.frequency", "not known"),
        ("My code failed and I felt annoyed, then I fixed it and moved on.",
         None, "no evidence"),
        ("I was sad when my friend moved away.", None, "no evidence"),
        ("I was nervous before the exam but it went fine.", None,
         "no evidence"),
        # Must still work:
        ("I get upset whenever someone criticises me, and it lasts for hours.",
         None, "evidence"),
        ("I'm anxious about what might happen at my exam tomorrow.", None,
         "evidence"),
        ("I worry sometimes.", "worry.frequency", "known"),
        ("It is really hard to stop.", "rumination.controllability", "known"),
    ]
    passed = 0

    for reply, key, expect in cases:
        objective = None

        if key:
            construct, attribute = key.split(".", 1)
            objective = {"construct": construct, "attribute": attribute}
            objective["objective"] = describe_evidence_objective(objective)

        result = extract_semantic_evidence(
            user_response=reply, conversation_context="No previous conversation.",
            objective=objective, known_evidence=None, passages=[])
        known = [i for i in result["evidence"]
                 if i["evidence_state"] == "known"
                 and i["value"] not in (False, None)]

        if expect == "not known":
            ok = not any(f"{i['construct']}.{i['attribute']}" == key
                         for i in known)
        elif expect == "no evidence":
            ok = not known
        elif expect == "known":
            ok = any(f"{i['construct']}.{i['attribute']}" == key
                     for i in known)
        else:
            ok = bool(known)

        passed += ok
        print(("PASS" if ok else "FAIL"), repr(reply[:60]),
              "->", [(i["construct"], i["attribute"], i["evidence_state"])
                     for i in result["evidence"]])
        time.sleep(4)

    print(f"\n{passed} of {len(cases)} passed")


def offline():
    stub("google.genai.types", GenerateContentConfig=lambda **k: None)
    stub("google", genai=stub("google.genai", Client=FakeClient,
                              types=sys.modules["google.genai.types"]))
    stub("dotenv", load_dotenv=lambda *a, **k: None)
    os.environ["GEMINI_API_KEY"] = "offline-test"

    from rag.llm import llm_evidence_extractor as ex

    results = []

    def check(name, condition):
        results.append(bool(condition))
        if not condition:
            print("FAIL ", name)

    def run(reply, construct, attribute, value, quote, objective=None):
        REPLY["text"] = json.dumps({"valence": "negative", "evidence": [{
            "construct": construct, "attribute": attribute, "value": value,
            "evidence_state": "known", "evidence_text": quote}],
            "clarification_question": None})
        out = ex.extract_semantic_evidence(
            user_response=reply, objective=objective)
        return out["evidence"][0]["evidence_state"] if out["evidence"] else None, out

    obj = {"construct": "worry", "attribute": "controllability",
           "objective": "x"}
    state, out = run("Sometimes I can stop it, sometimes I really can't.",
                     "worry", "controllability", "difficult",
                     "sometimes I really can't", obj)
    check("self-contradicting reply is uncertain", state == "uncertain")
    check("a clarification question is supplied",
          out["clarification_question"] == ex.HEDGE_CLARIFICATION)

    state, _ = run("It varies.", "worry", "controllability", "varies",
                   "It varies", obj)
    check("'varies' is never known", state == "uncertain")

    obj = {"construct": "social_evaluation", "attribute": "avoidance",
           "objective": "x"}
    state, _ = run("I guess I sometimes avoid those situations.",
                   "social_evaluation", "avoidance", True,
                   "avoid those situations", obj)
    check("'I guess' makes it uncertain even if the quote omits it",
          state == "uncertain")

    state, _ = run("Maybe it is work stress.", "stress_vulnerability",
                   "trigger", "work", "work stress",
                   {"construct": "stress_vulnerability",
                    "attribute": "trigger", "objective": "x"})
    check("'maybe' makes it uncertain", state == "uncertain")

    obj = {"construct": "worry", "attribute": "frequency", "objective": "x"}
    state, _ = run("I worry sometimes.", "worry", "frequency", "sometimes",
                   "I worry sometimes", obj)
    check("'sometimes' alone is still a real frequency answer",
          state == "known")

    state, _ = run("Almost every day.", "worry", "frequency", "almost every day",
                   "Almost every day", obj)
    check("a plain answer stays known", state == "known")

    state, _ = run("Maybe it's work, but I replay it every single night.",
                   "rumination", "frequency", "every single night",
                   "I replay it every single night",
                   {"construct": "rumination", "attribute": "frequency",
                    "objective": "x"})
    check("a hedge in another clause does not spread",
          state == "known")

    obj = {"construct": "worry", "attribute": "controllability",
           "objective": "x"}
    state, _ = run("Sometimes I can stop it, but sometimes I really can't.",
                   "worry", "controllability", "difficult",
                   "sometimes I really can't", obj)
    check("contradiction across 'but' is still caught", state == "uncertain")

    # Step 7: approximate numbers stay known
    pobj = {"construct": "worry", "attribute": "persistence",
            "objective": "x"}
    state, _ = run("Maybe half an hour.", "worry", "persistence",
                   "half an hour", "Maybe half an hour", pobj)
    check("'maybe' before a time stays known", state == "known")
    state, _ = run("I guess about an hour.", "worry", "persistence",
                   "an hour", "I guess about an hour", pobj)
    check("'I guess' before a time is still uncertain", state == "uncertain")
    state, _ = run("Maybe, I'm not sure how long.", "worry", "persistence",
                   "long", "Maybe, I'm not sure how long", pobj)
    check("'maybe' with no number is still uncertain",
          state == "uncertain")

    # Step 7: one sentence is not stored under both constructs
    REPLY["text"] = json.dumps({"valence": "negative", "evidence": [
        {"construct": c, "attribute": "controllability",
         "value": "difficult", "evidence_state": "known",
         "evidence_text": "I can't stop replaying it"}
        for c in ("rumination", "repetitive_negative_thinking")],
        "clarification_question": None})
    out = ex.extract_semantic_evidence(
        user_response="I can't stop replaying it.")
    constructs = [i["construct"] for i in out["evidence"]]
    check("duplicate umbrella evidence is dropped",
          constructs == ["rumination"])

    REPLY["text"] = json.dumps({"valence": "negative", "evidence": [
        {"construct": "repetitive_negative_thinking",
         "attribute": "controllability", "value": "difficult",
         "evidence_state": "known",
         "evidence_text": "I can't switch my brain off"}],
        "clarification_question": None})
    out = ex.extract_semantic_evidence(
        user_response="I can't switch my brain off.")
    check("umbrella evidence alone is kept", len(out["evidence"]) == 1)

    check("prompt keeps approximate numbers known",
          "approximate answer" in ex.SYSTEM_INSTRUCTION)
    check("prompt says a social setting is not social evaluation",
          "A SOCIAL SETTING IS NOT SOCIAL EVALUATION" in ex.SYSTEM_INSTRUCTION)
    check("prompt keeps the ordinary-event rule",
          "ORDINARY EVENTS ARE NOT PATTERNS" in ex.SYSTEM_INSTRUCTION)
    check("prompt makes hedges uncertain",
          "I guess I sometimes avoid it" in ex.SYSTEM_INSTRUCTION)

    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


live() if "--live" in sys.argv else offline()
