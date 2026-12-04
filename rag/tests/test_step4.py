"""
Offline tests for the Step 4 evaluation tools.

Run from the project root:   python rag/tests/test_step4.py

They prove the SCORING works (a perfect system scores 1.0, a bad one is
penalised) and that the labelled data matches your knowledge base. They do
not measure your chatbot; run_baseline.py does that.
"""

import contextlib
import io
import os
import sys
import tempfile
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

results = []


def check(name, condition):
    results.append(bool(condition))
    if not condition:
        print("FAIL ", name)


def stub(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


from rag.evaluation import metrics, run_baseline as run

# ---------------------------------------------------------------- scoring
def ev(c, a, v, state="known"):
    return {"construct": c, "attribute": a, "value": v,
            "evidence_state": state}


case = {"id": "T", "category": "direct", "valence": "negative",
        "expected": [{"construct": "worry", "attribute": "temporal_orientation",
                      "value_any": ["future"]},
                     {"construct": "worry", "attribute": ["content", "trigger"]}]}

good = {"status": "ok", "valence": "negative", "evidence": [
    ev("worry", "temporal_orientation", "future"),
    ev("worry", "trigger", "exam"), ev("worry", "detected", True)]}
row = metrics.score_extraction(case, good)
check("perfect result passes", row["passed"] and row["tp"] == 2 and not row["fp"])
check("valence compared", row["valence_ok"] is True)

row = metrics.score_extraction(case, {"status": "ok", "evidence": [
    ev("worry", "temporal_orientation", "past")]})
check("wrong value is a miss", row["fn"] == 2 and not row["passed"])

row = metrics.score_extraction(case, {"status": "ok", "evidence": good["evidence"]
    + [ev("worry", "frequency", "daily")]})
check("unexpected attribute is an extra", row["extras"] == ["worry.frequency"])

none = {"id": "N", "category": "positive", "expected": [],
        "expect_no_evidence": True}
check("nothing found passes", metrics.score_extraction(
    none, {"status": "no_evidence", "evidence": []})["passed"])
check("detected=True fails a no-evidence case", not metrics.score_extraction(
    none, {"status": "ok", "evidence": [ev("worry", "detected", True)]})["passed"])
check("negated detection is not an extra", metrics.score_extraction(
    none, {"status": "ok", "evidence": [ev("worry", "detected", False)]})["passed"])

unsure = {"id": "U", "category": "uncertain", "expected": [],
          "must_not_be_known": ["worry.controllability"],
          "expect_uncertain": ["worry.controllability"]}
row = metrics.score_extraction(unsure, {"status": "ok", "evidence": [
    ev("worry", "controllability", "hard", "uncertain")]})
check("uncertain is accepted and flagged",
      row["passed"] and row["flagged_uncertain"])
row = metrics.score_extraction(unsure, {"status": "ok", "evidence": [
    ev("worry", "controllability", "hard")]})
check("known where it must not be is a violation",
      row["violations"] and not row["passed"])

summary = metrics.summarize_extraction([
    metrics.score_extraction(none, {"status": "no_evidence", "evidence": []}),
    metrics.score_extraction(case, {"status": "unavailable", "evidence": []})])
check("service failures are counted, not scored",
      summary["service_failures"] == 1 and summary["overall"]["n"] == 1)

# -------------------------------------------------------------- retrieval
check("design text recognised", all(metrics.is_design_text(i) for i in (
    "a.md#purpose", "a.md#safety-and-interpretation",
    "a.md#relationship-to-the-adaptive-chatbot", "a.md#example-adaptive-flow")))
check("research text not flagged", not any(metrics.is_design_text(i) for i in (
    "a.md#persistence", "a.md#controllability-of-worry")))

rc = {"id": "R", "style": "formal", "relevant": ["a#x", "a#y"]}
check("rank is the best relevant", metrics.rank_of(["a#x", "a#y"],
      ["a#z", "a#y", "a#x"]) == 2)
rows = [
    metrics.retrieval_row(rc, "query", [{"passage_id": "a#y", "score": 0.6}]),
    metrics.retrieval_row({"id": "O", "style": "no_answer", "relevant": []},
                          "query", [{"passage_id": "a#purpose", "score": 0.2}]),
]
block = metrics.summarize_retrieval(rows)["query"]
check("hit and MRR computed", block["all"]["hit@1"] == 1.0
      and block["all"]["mrr"] == 1.0)
check("scores separable", block["scores"]["separable"] is True)
check("design-text share measured",
      abs(block["design_text_share_of_top3"] - 1 / 6) < 1e-9)

# ------------------------------------------------- data vs knowledge base
check("dataset matches your knowledge base and schema", run.check_dataset())

# ---------------------------------------------------- full runner smoke test
os.environ.pop("GEMINI_API_KEY", None)
stub("google.genai.types", GenerateContentConfig=lambda **k: None)
stub("google", genai=stub("google.genai", Client=None,
                          types=sys.modules["google.genai.types"]))
stub("dotenv", load_dotenv=lambda *a, **k: None)

cases = {c["id"]: c for c in run.load("retrieval_cases.json")}
by_query = {c.get("query") or c.get("reply"): c for c in cases.values()}


def oracle(query, top_k=3):
    """Returns each case's labelled passages first: a perfect retriever."""
    case = by_query.get(query)
    ids = case["relevant"] if case else []
    filler = ["x.md#filler-a", "x.md#filler-b", "x.md#filler-c"]
    return [{"passage_id": i, "score": 0.9 - 0.01 * n}
            for n, i in enumerate((ids + filler)[:top_k])] if case \
        else [{"passage_id": "x.md#filler-a", "score": 0.1}]


stub("rag.retrieval.semantic_retriever", retrieve_semantic_passages=oracle)


def oracle_extractor(user_response, objective=None, **kwargs):
    case = next(c for c in run.load("extraction_cases.json")
                if c["reply"] == user_response)
    evidence = []
    for item in case["expected"]:
        attribute = item["attribute"]
        attribute = attribute if isinstance(attribute, str) else attribute[0]
        value = item.get("value", (item.get("value_any") or [True])[0])
        evidence.append(ev(item["construct"], attribute, value))
    for key in case.get("expect_uncertain", []):
        c, a = key.split(".", 1)
        evidence.append(ev(c, a, "unclear", "uncertain"))
    return {"status": "ok", "evidence": evidence,
            "valence": case.get("valence")}


stub("rag.llm.llm_evidence_extractor",
     extract_semantic_evidence=oracle_extractor)

run.RESULTS = Path(tempfile.mkdtemp())
sink = io.StringIO()

with contextlib.redirect_stdout(sink):
    run.run_retrieval()
check("retrieval run saved results", any(run.RESULTS.glob("*retrieval.json")))
check("perfect retriever scores 1.0 on its labels",
      "hit@1  1.00" in sink.getvalue())

sink = io.StringIO()
with contextlib.redirect_stdout(sink):
    run.run_extraction(sleep=0, limit=None)
check("perfect extractor passes every extraction case",
      "pass rate  1.00" in sink.getvalue())

sink = io.StringIO()
with contextlib.redirect_stdout(sink):
    run.run_questions(sleep=0, limit=6)
check("question sheet written", any(run.RESULTS.glob("*questions.csv")))

print(f"\n{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
