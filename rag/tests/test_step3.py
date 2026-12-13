"""
Tests for Step 3: retrieval, questions, descriptions and schemas.

Run from the project root:

    python rag/tests/test_step3.py          offline, no API or model
    python rag/tests/test_step3.py --live   real Gemini questions
                                            (one call per case)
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
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

LIVE_CASES = [
    ("worry", "content", "I keep wondering how my presentation will go."),
    ("worry", "frequency", "I'm worried the demo will fail."),
    ("worry", "persistence", "It comes up almost every day."),
    ("worry", "controllability", "It stays for about half an hour."),
    ("rumination", "controllability", "I keep replaying the meeting."),
    ("social_evaluation", "perceived_judgment",
     "I get nervous when evaluators watch me."),
    ("negative_self_evaluation", "self_criticism",
     "I forgot a point while practising."),
    ("stress_vulnerability", "functional_impact",
     "Deadlines stress me every week."),
]


def live():
    sys.modules.setdefault("rag.retrieval.semantic_retriever", None)
    from rag.llm import llm_question_generator as generator
    from rag.assessment.adaptive_controller import (
        describe_evidence_objective)

    accepted = answered = 0

    for construct, attribute, reply in LIVE_CASES:
        objective = {"construct": construct, "attribute": attribute}
        objective["objective"] = describe_evidence_objective(objective)
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            question = generator.generate_follow_up_question(
                objective, [], latest_response=reply,
                conversation_history=[{"role": "User", "text": reply}])

        log = output.getvalue()
        print(f"\n{construct}.{attribute}\n  user: {reply}")

        if "generation failed" in log or "unavailable" in log:
            print("  NO REPLY from Gemini")
        else:
            answered += 1
            used_gemini = "Using a reviewed question" not in log
            accepted += used_gemini
            if not used_gemini:
                print(" ", " ".join(log.split()))
            print(f"  {'GEMINI  ' if used_gemini else 'FALLBACK'} {question}")

        time.sleep(4)

    print(f"\n{accepted} of {answered} Gemini questions accepted "
          f"({len(LIVE_CASES) - answered} had no reply)")
    print("Read each one: does it ask about the attribute shown above it?")


def offline():
    reply = {"text": "", "prompt": "", "fail": False}

    class FakeClient:
        def __init__(self, **kwargs):
            self.models = self

        def generate_content(self, **kwargs):
            if reply["fail"]:
                raise RuntimeError("offline")
            reply["prompt"] = kwargs.get("contents", "")
            return types.SimpleNamespace(text=reply["text"])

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
    semantic = {"status": "no_evidence", "evidence": [],
                "clarification_question": None, "valence": "positive"}
    stub("rag.llm.llm_evidence_extractor",
         extract_semantic_evidence=lambda **k: dict(semantic))
    stub("rag.llm.llm_intent_classifier",
         classify_user_intent=lambda *a, **k: {"intent": "answer"})
    stub("rag.retrieval.semantic_retriever",
         retrieve_semantic_passages=lambda q, top_k=3: [])
    os.environ["GEMINI_API_KEY"] = "offline-test"

    from rag.retrieval.passage_retriever import split_into_passages
    from rag.retrieval.query_builder import (
        build_user_query, retrieve_for_objective)
    from rag.llm import llm_question_generator as g
    from rag.assessment.adaptive_controller import (
        ASSESSMENT_ATTRIBUTES, describe_evidence_objective)
    from rag.tests import test_adaptive_conversation as chat
    from rag.tests.engine_output import show_engine_messages
    show_engine_messages()

    results = []

    def check(name, condition):
        results.append(bool(condition))
        if not condition:
            print("FAIL ", name)

    # Passages
    document = {"source": "a.md", "content":
                "# Title\n\n## 1. Persistence\nHow long it lasts.\n\n"
                "## 2. Sources\nSmith.\n\n## 3. Empty\n\n"
                "## 4. Persistence\nAgain.\n\n## 14. Source\nJones."}
    parts = split_into_passages(document)
    ids = [p["passage_id"] for p in parts]
    check("title-only, empty and source sections removed",
          ids == ["a.md#persistence", "a.md#persistence-2"])
    check("passages carry the document title",
          all(p["content"].startswith("# Title") for p in parts))
    renumbered = {"source": "a.md", "content":
                  "# Title\n\n## New\nText.\n\n## 9. Persistence\nHow long."}
    check("IDs survive added and renumbered sections",
          "a.md#persistence" in
          [p["passage_id"] for p in split_into_passages(renumbered)])
    intro = split_into_passages(
        {"source": "b.md", "content": "# T\nReal introduction text."})
    check("introduction with text is kept",
          [p["passage_id"] for p in intro] == ["b.md#introduction"])

    real = []
    for path in sorted((ROOT / "rag" / "knowledge_base").glob("*.md")):
        real += split_into_passages(
            {"source": path.name,
             "content": path.read_text(encoding="utf-8")})
    all_ids = [p["passage_id"] for p in real]
    check("your passage IDs are unique", len(all_ids) == len(set(all_ids)))
    check("no source sections in your index",
          not any(i.endswith(("#source", "#sources", "#references"))
                  for i in all_ids))
    print(f"INFO  passages in your knowledge base: {len(real)}")

    # Queries
    check("short reply is not searched", build_user_query("Daily.") is None)
    check("topic and reply are combined",
          build_user_query("it keeps me up at night", "the demo")
          == "the demo. it keeps me up at night")
    scores = {"objective": {"x": 0.9, "y": 0.5, "z": 0.1},
              "words": {"x": 0.1, "y": 0.8, "z": 0.2}}

    def retrieve(query, top_k=3):
        ranked = sorted(scores[query].items(), key=lambda i: -i[1])
        return [{"passage_id": k, "score": v} for k, v in ranked[:top_k]]

    mixed = retrieve_for_objective(
        retrieve, "objective", "words", top_k=2, objective_weight=0.5)
    check("both queries affect the ranking",
          [p["passage_id"] for p in mixed] == ["y", "x"])
    default = retrieve_for_objective(retrieve, "objective", "words", top_k=2)
    check("default weights favour the objective",
          [p["passage_id"] for p in default] == ["x", "y"])
    check("objective alone still works",
          retrieve_for_objective(retrieve, "objective", None, top_k=1)[0]
          ["passage_id"] == "x")

    # Stricter question check
    from rag.llm.llm_question_generator import is_question_aligned_with_objective as aligned
    tgt = {"construct": "emotional_reactivity", "attribute": "intensity"}
    check("question with no wording about the target is rejected",
          not aligned("Could you tell me more about that?", tgt))
    check("question that asks about the target is accepted",
          aligned("When that reaction comes, how strong does the feeling get?", tgt))
    check("vague 'tell me about the surprise' question is rejected",
          not aligned("Does that surprise you?", {"construct": "emotional_reactivity", "attribute": "sensitivity"}))

    check("question prompt forbids adding new feeling words",
          "Do not add" in g.SYSTEM_INSTRUCTION
          and "at most one example" in g.SYSTEM_INSTRUCTION)

    # Design text is left out of the index
    from rag.retrieval.passage_filter import is_design_text, keep_passage
    check("design text is recognised",
          is_design_text("rumination.md#example-adaptive-flow")
          and is_design_text("worry_future_threat.md#purpose"))
    check("research text is kept",
          keep_passage({"passage_id": "rumination.md#persistence"})
          and not keep_passage({"passage_id": "rumination.md#purpose"}))

    # Descriptions and fallbacks
    pairs = [(c, a) for c, attrs in ASSESSMENT_ATTRIBUTES.items()
             for a in attrs]
    objectives = [{"construct": c, "attribute": a,
                   "objective": describe_evidence_objective(
                       {"construct": c, "attribute": a})}
                  for c, a in pairs]
    check("every objective has a description",
          not any(o["objective"].startswith("Collect information")
                  for o in objectives))
    check("every objective has two reviewed questions",
          all(len(g.FALLBACK_QUESTIONS.get(p, ())) == 2 for p in pairs))
    bad = [(o["construct"], o["attribute"], q) for o in objectives
           for q in g.FALLBACK_QUESTIONS[(o["construct"], o["attribute"])]
           if not g.is_question_aligned_with_objective(q, o)]
    check(f"reviewed questions pass the checks {bad}", not bad)
    for o in objectives:
        history = []
        for _ in range(2):
            q = g.generate_non_repeated_fallback_question(o, history)
            history.append({"role": "Assistant", "text": q})
        check(f"second wording available: {o['construct']}.{o['attribute']}",
              history[0]["text"] and history[1]["text"]
              and g.generate_non_repeated_fallback_question(o, history)
              is None)

    # Questions rejected in your logs
    for attribute, question in [
        ("content", "What specifically concerns you about how the "
                    "presentation might turn out?"),
        ("content", "What specific outcome regarding the presentation are "
                    "you anticipating the most?"),
        ("frequency", "How frequently do these thoughts about your "
                      "presentation and potential difficulties come up for "
                      "you leading up to the event?"),
        ("frequency", "How often do these thoughts about your presentation "
                      "come up leading up to the event?"),
        ("frequency", "On how many days leading up to the presentation do "
                      "these thoughts about things going wrong typically "
                      "start appearing?"),
    ]:
        check(f"accepted: {question[:45]}",
              g.is_question_aligned_with_objective(
                  question, {"construct": "worry", "attribute": attribute}))

    control = {"construct": "worry", "attribute": "controllability"}
    for question in [
        "How often do you worry?",
        "How long do these worries last?",
        "How hard is it to stop, and how often does it happen?",
        "Is it hard to stop? Does it return?",
        "Is your neurotic worry hard to stop?",
        "Tell me about your worry.",
    ]:
        check(f"rejected: {question}",
              not g.is_question_aligned_with_objective(question, control))

    earlier = [{"role": "Assistant", "construct": "worry",
                "attribute": "frequency",
                "text": "How often does the worry about your demo come up?"}]
    check("reworded repeat of the same objective is caught",
          g.is_question_repetitive(
              "How often does this worry about your demo come up?", earlier,
              {"construct": "worry", "attribute": "frequency"}))
    check("similar wording for another objective is allowed",
          not g.is_question_repetitive(
              "How long does the worry about your demo last?", earlier,
              {"construct": "worry", "attribute": "persistence"}))

    objective = dict(control, objective="Determine control.")
    reply["text"] = "When it starts, what helps you set the worry aside?"
    with contextlib.redirect_stdout(io.StringIO()):
        question = g.generate_follow_up_question(
            objective, [], latest_response="It stays a while.",
            known_evidence={"persistence": "a while"},
            conversation_history=[{"role": "Assistant", "text": "Old?",
                                   "construct": "worry",
                                   "attribute": "controllability"}])
    check("natural Gemini question is used", question == reply["text"])
    check("prompt lists known answers and the retry note",
          "persistence = a while" in reply["prompt"]
          and "already asked and not answered" in reply["prompt"])
    reply["fail"] = True
    with contextlib.redirect_stdout(io.StringIO()):
        question = g.generate_follow_up_question(objective, [])
    check("API failure uses a reviewed question",
          question == g.generate_fallback_question(objective))
    reply["fail"] = False
    reply["text"] = ""

    # Open questions
    open_goal = {"construct": "worry", "attribute": "content"}
    reply["text"] = "How have your days been going lately?"
    with contextlib.redirect_stdout(io.StringIO()):
        q = g.generate_open_question(latest_response="Fine.")
    check("valid Gemini open question is used", q == reply["text"])
    reply["text"] = "You are neurotic, aren't you?"
    with contextlib.redirect_stdout(io.StringIO()):
        q = g.generate_open_question(latest_response="Fine.", tone="positive")
    check("diagnostic open question is rejected for a reviewed one",
          q.startswith("I'm glad to hear that. ") and "neurotic" not in q)
    reply["text"] = "Two questions? Really?"
    with contextlib.redirect_stdout(io.StringIO()):
        q = g.generate_open_question(latest_response="Fine.")
    check("several questions are rejected", q in g.OPEN_QUESTIONS)
    reply["fail"] = True
    with contextlib.redirect_stdout(io.StringIO()):
        q = g.generate_open_question(passages=None)
    check("API failure still gives a question", q.endswith("?"))
    reply["fail"] = False
    used = [{"role": "Assistant", "text": t} for t in g.OPEN_QUESTIONS]
    with contextlib.redirect_stdout(io.StringIO()):
        q = g.generate_open_question(conversation_history=used)
    check("when every reviewed question is used a last one is available",
          q.endswith(".") or q.endswith("?"))
    # The same reviewed question must not be asked again, even when it
    # was asked earlier with a lead-in such as "Thanks for sharing."
    asked = []
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(len(g.OPEN_QUESTIONS)):
            asked.append(g.generate_open_question(
                conversation_history=[
                    {"role": "Assistant", "text": t} for t in asked],
                tone="neutral"))
    check("open questions never repeat while others are available",
          len({q.replace("Thanks for sharing. ", "") for q in asked})
          == len(g.OPEN_QUESTIONS))
    reply["text"] = ""
    del open_goal

    # Conversation
    def run(state, text):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            return chat.process_user_response(state, text), output.getvalue()

    state = chat.create_assessment_state()
    result, output = run(state, "I always enjoy my morning walk today.")
    check("positive opening is acknowledged",
          result and "I'm glad to hear that" in output)
    result, output = run(state, "I enjoy it every day.")
    check("second positive reply gets an open question, not an ending",
          result and result.get("status") == "awaiting_open_question")
    check("the open question is kept in the history",
          state["conversation"]["history"][-1]["role"] == "Assistant")
    statuses = []
    for _ in range(2):
        result, output = run(state, "Nothing much, really.")
        statuses.append(result and result.get("status"))
    check("repeated empty turns lead to a check-in, not an ending",
          statuses[-1] == "awaiting_confirmation"
          and chat.OPEN_CHECK_IN in output)
    result, output = run(state, "yes")
    check("choosing to continue brings another open question",
          result and result.get("status") == "awaiting_open_question"
          and state["conversation"]["open_turns"] == 0)
    result, output = run(state, "I'd like to stop now.")
    check("a later stop is respected", result is None
          and state["conversation"]["termination_reason"] == "user_exit")

    semantic.update(status="ok", valence="negative", evidence=[
        {"construct": "worry", "attribute": "detected", "value": True,
         "evidence_state": "known"}])
    state = chat.create_assessment_state()
    result, _ = run(state, "I worry about things lately.")
    check("empty retrieval does not end the assessment",
          result and result.get("construct") == "worry")
    check("question history remembers its objective",
          state["conversation"]["history"][-1].get("attribute")
          == result["attribute"])

    state = chat.create_assessment_state()
    state["constructs"]["worry"]["detected"] = True
    state["conversation"]["history"] = [
        {"role": "Assistant", "text": q} for q in
        g.FALLBACK_QUESTIONS[("worry", "temporal_orientation")]]
    result, _ = run(state, "I worry about things lately.")
    check("used-up objective is skipped without asking permission",
          result and result.get("attribute") == "content"
          and "worry.temporal_orientation"
          in state["conversation"]["skipped_objectives"])

    # Schema
    from rag.assessment.assessment_state import CONSTRUCTS
    paths = [p for p in ROOT.rglob("behavioral_evidence_schema.json")
             if ".venv" not in p.parts]
    if len(paths) == 1:
        schema = json.loads(paths[0].read_text(encoding="utf-8"))
        check("schema JSON matches the code", all(
            set(schema["constructs"][c]["attributes"]) == set(a)
            for c, a in CONSTRUCTS.items()))
    else:
        check(f"one schema JSON expected, found {paths}", False)

    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


live() if "--live" in sys.argv else offline()
