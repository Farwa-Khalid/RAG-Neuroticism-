"""
Offline audit of evidence extraction, question generation and schemas.

Run from the project root:   python audit_extraction.py

Gemini and the retriever are replaced with stand-ins: no API calls, no
model loading, no file changes. FAIL means the expected behaviour is absent.
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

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


genai_types = stub("google.genai.types",
                   GenerateContentConfig=lambda **k: None)
genai = stub("google.genai", Client=FakeClient, types=genai_types)
stub("google", genai=genai)
stub("dotenv", load_dotenv=lambda *a, **k: None)
stub("rag.retrieval.semantic_retriever",
     retrieve_semantic_passages=lambda q, top_k=3: [
         {"source": "stub.md", "content": "stub"}])
os.environ["GEMINI_API_KEY"] = "offline-test"

from archive import evidence_extractor as rules
from rag.assessment.assessment_state import (
    CONSTRUCTS, create_assessment_state, apply_extracted_evidence)
from rag.assessment.adaptive_controller import (
    ASSESSMENT_ATTRIBUTES, get_next_assessment_objective,
    describe_evidence_objective)
from rag.llm import llm_evidence_extractor as semantic
from rag.llm import llm_question_generator as generator

results = []


def check(name, passed, detail=""):
    results.append(passed)
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")


def general(text):
    return rules.extract_behavioral_evidence(text)


def answer(text, construct, attribute):
    found = rules.extract_contextual_answer(
        text, {"construct": construct, "attribute": attribute})
    return found.get(construct, {}).get(attribute)


print("\n-- Positive or neutral text must not start an assessment --")
for text in ["I had a great day today.",
             "I am excited about what will happen tomorrow.",
             "I always enjoy my morning walk today."]:
    found = general(text)
    state = create_assessment_state()
    apply_extracted_evidence(state, found)
    objective = get_next_assessment_objective(state)
    check(repr(text), objective is None, f"(evidence: {found})")

print("\n-- Negation must not become detection --")
for text, construct in [
    ("I never replay conversations in my head.", "rumination"),
    ("I don't care what people think.", "social_evaluation"),
    ("I am not stressed at all.", "stress_vulnerability"),
    ("I am no longer worried.", "worry"),
    ("I don’t worry.", "worry"),
]:
    value = general(text).get(construct, {}).get("detected")
    check(repr(text), value is not True, f"({construct}.detected={value})")

mixed = general("I'm not worried about exams, but I keep replaying "
                "yesterday's argument.")
check("denial keeps the other construct", "rumination" in mixed,
      f"(evidence: {mixed})")

print("\n-- Context answers --")
cases = [
    ("I am not able to stop it.", "rumination", "controllability", "difficult"),
    ("It never leaves my mind.", "rumination", "controllability", "difficult"),
    ("Yes, no matter what I do it comes back.", "worry", "repetition", True),
    ("It never stops, it happens all the time.", "worry", "frequency", "often"),
    ("Half an hour.", "worry", "persistence", "minutes"),
    ("About two hours.", "emotional_reactivity", "recovery", "hours"),
]
for text, construct, attribute, expected in cases:
    value = answer(text, construct, attribute)
    check(f"{text!r} -> {attribute}", value == expected,
          f"(expected {expected!r}, got {value!r})")

for text, attribute, expected in [
    ("I am worried, but not often.", "frequency", "rarely"),
    ("I keep replaying what I could have said yesterday.",
     "temporal_orientation", "past"),
]:
    found = general(text)
    values = {c: a[attribute] for c, a in found.items() if attribute in a}
    check(f"{text!r} -> {attribute}",
          bool(values) and set(values.values()) == {expected}, f"({values})")

print("\n-- Uncertainty --")
state = create_assessment_state()
apply_extracted_evidence(state, rules.extract_contextual_answer(
    "I don't know.", {"construct": "worry", "attribute": "frequency"}))
records = state["evidence_history"]
check("'I don't know' is not stored as known",
      not any(r["state"] == "known" for r in records), f"({records})")

print("\n-- Semantic extractor --")


def gemini(text, construct, attribute, value, quote, question=None,
           evidence_state="known"):
    REPLY["text"] = json.dumps({"evidence": [{
        "construct": construct, "attribute": attribute, "value": value,
        "evidence_state": evidence_state, "evidence_text": quote}],
        "clarification_question": question})
    return semantic.extract_semantic_evidence(text)


out = gemini("I enjoy painting.", "worry", "detected", True, "I")
check("a one-letter quote cannot support a claim", not out["evidence"])

for text in ["I get stressed every day.",
             "Yes, it happens repeatedly."]:
    out = gemini(text, "stress_vulnerability", "detected", True, text)
    check(f"stated repetition is not asked again: {text!r}",
          "happen repeatedly" not in (out["clarification_question"] or ""))

matches = [p for p in ROOT.rglob("test_adaptive_conversation.py")
           if "site-packages" not in p.parts]
if len(matches) == 1:
    spec = importlib.util.spec_from_file_location("chat_audit", matches[0])
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)
    asked = "What was on your mind at that point?"
    REPLY["text"] = json.dumps(
        {"evidence": [], "clarification_question": asked})
    state = chat.create_assessment_state()
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        chat.process_user_response(state, "Same as always.")
    check("clarification with no evidence reaches the user",
          any(t.get("text") == asked
              for t in state["conversation"]["history"]))
else:
    print(f"SKIP  conversation file not uniquely found: {matches}")

print("\n-- Question generator --")
eligible = [{"construct": c, "attribute": a,
             "objective": describe_evidence_objective(
                 {"construct": c, "attribute": a})}
            for c in ASSESSMENT_ATTRIBUTES
            for a in sorted(ASSESSMENT_ATTRIBUTES[c])]
blocked = [f"{o['construct']}.{o['attribute']}" for o in eligible
           if not generator.generate_non_repeated_fallback_question(o, [])]
check("every eligible objective has a usable fallback", not blocked,
      f"({len(blocked)} of {len(eligible)} blocked: {blocked})")

first = generator.generate_fallback_question(
    {"construct": "worry", "attribute": "persistence"})
second = generator.generate_fallback_question(
    {"construct": "rumination", "attribute": "persistence"})
check("same attribute, different construct is not a repeat",
      not generator.is_question_repetitive(
          second, [{"role": "Assistant", "text": first}]))

natural = "When that thought returns, how hard is it to stop thinking about it?"
check("a natural controllability question is accepted",
      generator.is_question_aligned_with_objective(
          natural, {"construct": "rumination",
                    "attribute": "controllability"}))

print("\n-- Schema consistency --")
paths = [p for p in ROOT.rglob("behavioral_evidence_schema.json")
         if "site-packages" not in p.parts]
if len(paths) == 1:
    schema = json.loads(paths[0].read_text(encoding="utf-8"))["constructs"]
    differences = {}
    for construct, attributes in CONSTRUCTS.items():
        listed = set(schema.get(construct, {}).get("attributes", []))
        if listed != set(attributes):
            differences[construct] = sorted(listed ^ set(attributes))
    check("JSON schema matches assessment state", not differences,
          f"({differences})")
else:
    print(f"SKIP  schema JSON not uniquely found: {paths}")

print(f"\n{sum(results)} passed, {len(results) - sum(results)} failed")