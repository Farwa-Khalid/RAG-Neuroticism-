"""
Baseline evaluation for the adaptive neuroticism chatbot.

Run from the project root:

    python rag/evaluation/run_baseline.py check
    python rag/evaluation/run_baseline.py retrieval
    python rag/evaluation/run_baseline.py extraction   [--sleep 4] [--limit N]
    python rag/evaluation/run_baseline.py questions    [--sleep 4] [--limit N]
    python rag/evaluation/run_baseline.py review       (CSV for label review)

`check` and `review` need no model or API. `retrieval` loads your embedder.
`extraction` and `questions` call Gemini (one call per case).

Results are written to rag/evaluation/results/ with a date, so that later
versions (for example a reflection layer) can be compared with this one.
The labels are DRAFTS. Review them before quoting any number.
"""

import argparse
import contextlib
import csv
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from rag.evaluation import metrics

DATA = ROOT / "rag" / "evaluation" / "data"
RESULTS = ROOT / "rag" / "evaluation" / "results"

SEEDS = {
    "worry": "I keep worrying about my final presentation next week.",
    "rumination": "I keep replaying a conversation I had with my manager.",
    "emotional_reactivity": "I get really upset when people criticise my work.",
    "social_evaluation": "I get nervous when other people are evaluating me.",
    "stress_vulnerability": "Deadlines pile up and I feel under a lot of stress.",
    "negative_self_evaluation": "I am very hard on myself when I make mistakes.",
    "repetitive_negative_thinking": "My thoughts keep going round the same things.",
}


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))["cases"]


def objective_for(key):
    from rag.assessment.adaptive_controller import describe_evidence_objective

    construct, attribute = key.split(".", 1)
    objective = {"construct": construct, "attribute": attribute}
    objective["objective"] = describe_evidence_objective(objective)

    return objective


def save(name, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    path = RESULTS / f"{stamp}_{name}.json"
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nSaved {path}")

    return path


def pct(value):
    return "  n/a" if value is None else f"{value:5.2f}"


# ------------------------------------------------------------------ check
def known_passage_ids():
    from rag.retrieval.passage_retriever import split_into_passages

    ids = set()

    for path in sorted((ROOT / "rag" / "knowledge_base").glob("*.md")):
        for passage in split_into_passages({
            "source": path.name,
            "content": path.read_text(encoding="utf-8"),
        }):
            ids.add(passage["passage_id"])

    return ids


def check_dataset():
    from rag.assessment.assessment_state import CONSTRUCTS

    problems = []
    ids = known_passage_ids()
    retrieval = load("retrieval_cases.json")
    extraction = load("extraction_cases.json")

    for case in retrieval:
        for passage_id in case["relevant"]:
            if passage_id not in ids:
                problems.append(f"{case['id']}: unknown passage {passage_id}")

    def pair_ok(key):
        construct, attribute = key.split(".", 1)
        return attribute in CONSTRUCTS.get(construct, [])

    for case in extraction:
        keys = list(case.get("must_not_be_known", [])) \
            + list(case.get("expect_uncertain", [])) \
            + list(case.get("allowed_extra", []))

        if case.get("objective"):
            keys.append(case["objective"])

        for item in case["expected"]:
            attributes = item["attribute"]
            attributes = [attributes] if isinstance(attributes, str) else attributes
            keys += [f"{item['construct']}.{a}" for a in attributes]

        for key in keys:
            if not pair_ok(key):
                problems.append(f"{case['id']}: unknown attribute {key}")

    for name, cases in (("retrieval", retrieval), ("extraction", extraction)):
        seen = [c["id"] for c in cases]

        if len(seen) != len(set(seen)):
            problems.append(f"duplicate ids in {name} cases")

    print(f"{len(retrieval)} retrieval cases, {len(extraction)} extraction "
          f"cases, {len(ids)} passages in your knowledge base")

    # Which constructs have dedicated knowledge?
    cited = {}

    for case in retrieval:
        for passage_id in case["relevant"]:
            cited[passage_id.split("#")[0]] = cited.get(
                passage_id.split("#")[0], 0) + 1

    print("Passages cited per knowledge file:", cited)

    for problem in problems:
        print("PROBLEM", problem)

    print("Dataset OK." if not problems else f"{len(problems)} problems.")

    return not problems


# ------------------------------------------------------------- retrieval
def run_retrieval():
    from rag.retrieval.semantic_retriever import retrieve_semantic_passages
    from rag.retrieval.query_builder import retrieve_for_objective

    rows = []

    for case in load("retrieval_cases.json"):
        if case["kind"] == "query":
            rows.append(metrics.retrieval_row(
                case, "query",
                retrieve_semantic_passages(case["query"], top_k=5)))
            continue

        objective = objective_for(case["objective"])["objective"]
        reply = case["reply"]

        for variant, objective_text, user_text in (
            ("objective_only", objective, None),
            ("reply_only", None, reply),
            ("combined", objective, reply),
        ):
            rows.append(metrics.retrieval_row(
                case, variant,
                retrieve_for_objective(
                    retrieve_semantic_passages,
                    objective_text, user_text, top_k=5)))

    summary = metrics.summarize_retrieval(rows)

    for variant, block in summary.items():
        print(f"\n=== retrieval: {variant} ===")

        for name, values in block.items():
            if name in {"design_text_share_of_top3", "scores"}:
                continue

            print(f"{name:<22} n={values['n']:>2}  hit@1 {pct(values['hit@1'])}"
                  f"  hit@3 {pct(values['hit@3'])}  hit@5 {pct(values['hit@5'])}"
                  f"  MRR {pct(values['mrr'])}")

        print(f"design-text share of top 3: "
              f"{block['design_text_share_of_top3']:.2f}")
        print("scores:", block["scores"])

    misses = [r for r in rows if r["relevant"]
              and (not r["rank"] or r["rank"] > 3)]
    print(f"\nMisses (no relevant passage in top 3): {len(misses)}")

    for r in misses:
        print(f"  {r['id']} [{r['variant']}] rank={r['rank']} "
              f"top={r['top_ids'][:2]}")

    save("retrieval", {"summary": summary, "rows": rows})


# ------------------------------------------------------------ extraction
def run_extraction(sleep, limit, ids=None):
    from rag.llm.llm_evidence_extractor import extract_semantic_evidence
    from rag.llm.llm_question_generator import FALLBACK_QUESTIONS
    from rag.retrieval.semantic_retriever import retrieve_semantic_passages
    from rag.retrieval.query_builder import retrieve_for_objective

    rows = []
    cases = load("extraction_cases.json")

    if ids:
        wanted = {i.strip().upper() for i in ids.split(",")}
        cases = [c for c in cases if c["id"] in wanted]

    cases = cases[:limit]

    for index, case in enumerate(cases, 1):
        objective = objective_for(case["objective"]) if case["objective"] else None
        context = "No previous conversation."

        if objective:
            pair = (objective["construct"], objective["attribute"])
            question = FALLBACK_QUESTIONS.get(pair, ("",))[0]
            context = f"Assistant: {question}\nUser: {case['reply']}"

        try:
            passages = retrieve_for_objective(
                retrieve_semantic_passages,
                objective["objective"] if objective else None,
                case["reply"], top_k=3)
        except Exception:
            passages = []

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = extract_semantic_evidence(
                    user_response=case["reply"],
                    conversation_context=context,
                    objective=objective,
                    known_evidence=None,
                    passages=passages)
        except Exception as error:
            result = {"status": "unavailable", "evidence": [],
                      "error": str(error)}

        row = metrics.score_extraction(case, result)
        row["reply"] = case["reply"]
        row["evidence"] = result.get("evidence", [])
        rows.append(row)

        mark = "PASS" if row["passed"] else "FAIL"
        print(f"{index:>2}/{len(cases)} {mark} {case['id']} "
              f"[{case['category']}] {case['reply'][:50]!r}")

        if not row["passed"]:
            print(f"      missed {row['fn']}, extra {row['extras']}, "
                  f"violations {row['violations']}, status {row['status']}")

        time.sleep(sleep)

    summary = metrics.summarize_extraction(rows)
    overall = summary["overall"]
    print("\n=== extraction ===")
    print(f"cases scored {overall['n']}  pass rate {pct(overall['pass_rate'])}"
          f"  precision {pct(overall['precision'])}"
          f"  recall {pct(overall['recall'])}  F1 {pct(overall['f1'])}"
          f"  valence {pct(overall['valence_accuracy'])}")

    for name, values in summary["by_category"].items():
        print(f"  {name:<20} n={values['n']:>2}  pass {pct(values['pass_rate'])}")

    for key in ("service_failures", "false_positive_rate_on_no_evidence_cases",
                "must_not_be_known_violations",
                "uncertain_flagged_as_uncertain"):
        print(f"{key}: {summary[key]}")

    save("extraction", {"summary": summary, "rows": rows})


# ------------------------------------------------------------- questions
def run_questions(sleep, limit):
    from rag.assessment.adaptive_controller import ASSESSMENT_ATTRIBUTES
    from rag.llm.llm_question_generator import (
        generate_follow_up_question, is_question_aligned_with_objective)
    from rag.retrieval.semantic_retriever import retrieve_semantic_passages
    from rag.retrieval.query_builder import retrieve_for_objective

    objectives = [
        objective_for(f"{construct}.{attribute}")
        for construct, attributes in ASSESSMENT_ATTRIBUTES.items()
        for attribute in attributes
    ][:limit]

    rows = []

    for index, objective in enumerate(objectives, 1):
        seed = SEEDS[objective["construct"]]
        passages = retrieve_for_objective(
            retrieve_semantic_passages, objective["objective"], seed, top_k=3)
        log = io.StringIO()

        with contextlib.redirect_stdout(log):
            question = generate_follow_up_question(
                objective, passages, current_concern=seed,
                latest_response=seed,
                conversation_history=[{"role": "User", "text": seed}])

        used_gemini = "Using a reviewed question" not in log.getvalue()
        rows.append({
            "construct": objective["construct"],
            "attribute": objective["attribute"],
            "seed_reply": seed,
            "question": question,
            "source": "gemini" if used_gemini else "reviewed_fallback",
            "words": len((question or "").split()),
            "passes_checks": is_question_aligned_with_objective(
                question, objective),
            # To be filled in by you:
            "asks_target_attribute_0_1": "",
            "natural_1_to_5": "",
            "leading_or_diagnostic_0_1": "",
            "repeats_known_info_0_1": "",
        })
        print(f"{index:>2}/{len(objectives)} {objective['construct']}."
              f"{objective['attribute']} [{rows[-1]['source']}]\n      "
              f"{question}")
        time.sleep(sleep)

    gemini = sum(r["source"] == "gemini" for r in rows)
    print(f"\nGemini questions accepted: {gemini} of {len(rows)}")
    path = save("questions", {"rows": rows})

    with open(path.with_suffix(".csv"), "w", newline="",
              encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Rating sheet: {path.with_suffix('.csv')}\n"
          "Fill the last four columns for every row; this is the measured "
          "question-quality baseline.")


# ---------------------------------------------------------------- weights
def run_weights():
    """Score the objective/user-words split on the pair cases."""

    from rag.retrieval.semantic_retriever import retrieve_semantic_passages
    from rag.retrieval.query_builder import retrieve_for_objective

    cases = [c for c in load("retrieval_cases.json") if c["kind"] == "pair"]
    print(f"{len(cases)} pair cases. This is a small sample: treat the "
          "result as a hint, not proof.\n")
    print("objective weight   hit@1   hit@3   MRR")
    best = None

    for weight in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
        rows = []

        for case in cases:
            objective = objective_for(case["objective"])["objective"]
            rows.append(metrics.retrieval_row(
                case, "combined",
                retrieve_for_objective(
                    retrieve_semantic_passages, objective, case["reply"],
                    top_k=5, objective_weight=weight)))

        block = metrics.summarize_retrieval(rows)["combined"]["objective_plus_reply"]
        print(f"{weight:>8.1f}         {pct(block['hit@1'])}   "
              f"{pct(block['hit@3'])}   {pct(block['mrr'])}")

        if best is None or (block["hit@1"], block["hit@3"]) > best[1]:
            best = (weight, (block["hit@1"], block["hit@3"]))

    print(f"\nBest on this sample: objective weight {best[0]}. Ties keep "
          "the higher weight. Set OBJECTIVE_WEIGHT in query_builder.py.")


# ---------------------------------------------------------------- review
def export_extraction_review():
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "extraction_labels_to_review.csv"

    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "category", "reply", "objective",
                         "expected_known", "allowed_extra",
                         "must_not_be_known", "your_changes"])

        for case in load("extraction_cases.json"):
            expected = " | ".join(
                f"{e['construct']}.{e['attribute']}"
                if isinstance(e["attribute"], str)
                else f"{e['construct']}.({' or '.join(e['attribute'])})"
                for e in case.get("expected", []))
            writer.writerow([
                case["id"], case["category"], case["reply"],
                case.get("objective", ""), expected,
                " | ".join(case.get("allowed_extra", [])),
                " | ".join(case.get("must_not_be_known", [])), ""])

    print(f"Wrote {path}")



def export_review():
    RESULTS.mkdir(parents=True, exist_ok=True)
    ids = known_passage_ids()
    path = RESULTS / "retrieval_labels_to_review.csv"

    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "style", "query_or_reply", "objective",
                         "relevant_passages", "your_changes"])

        for case in load("retrieval_cases.json"):
            writer.writerow([
                case["id"], case["style"],
                case.get("query") or case.get("reply"),
                case.get("objective", ""),
                " | ".join(case["relevant"]), ""])

    print(f"Wrote {path}\nPassages available: {len(ids)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=[
        "check", "retrieval", "extraction", "questions", "review",
        "review-extraction", "weights"])
    parser.add_argument("--sleep", type=float, default=4.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", default=None,
                        help="comma list, e.g. E19,E24,E30 (extraction only)")
    args = parser.parse_args()

    if args.mode == "check":
        sys.exit(0 if check_dataset() else 1)
    elif args.mode == "review":
        export_review()
    elif args.mode == "retrieval":
        run_retrieval()
    elif args.mode == "weights":
        run_weights()
    elif args.mode == "review-extraction":
        export_extraction_review()
    elif args.mode == "extraction":
        run_extraction(args.sleep, args.limit, args.ids)
    else:
        run_questions(args.sleep, args.limit)


if __name__ == "__main__":
    main()
