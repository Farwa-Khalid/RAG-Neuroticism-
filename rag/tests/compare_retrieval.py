"""
Compare your fine-tuned embedder with base MPNet for RETRIEVAL ONLY.

Run from the project root:

    python rag/tests/compare_retrieval.py

The first run downloads sentence-transformers/all-mpnet-base-v2.
Nothing in your project or prediction model is changed.

The expected passages below were chosen from section HEADINGS. Review them
against the passage text before quoting any result in your report. This is
a small first check, not a validated benchmark.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.retrieval.knowledge_retriever import load_documents
from rag.retrieval.passage_retriever import split_into_passages

PROJECT_MODEL = (
    ROOT / "neuroticism_module" / "mpnet_embedder" / "mpnet_embedder"
)
BASE_MODEL = "sentence-transformers/all-mpnet-base-v2"

W = "worry_future_threat.md#"
R = "rumination.md#"
N = "repetitive_negative_thinking.md#"
S = "social_evaluation.md#"
E = "emotional_reactivity.md#"

CONTROL = [W + "controllability-of-worry", N + "controllability",
           R + "controllability"]
PERSIST = [R + "persistence", N + "persistence", W + "persistence"]

# (style, query, acceptable passage IDs)
CASES = [
    ("formal", "How difficult is it to control or stop worrying?", CONTROL),
    ("everyday", "I just can't switch my brain off.",
     CONTROL + [N + "difficulty-switching"]),
    ("formal", "How long does repetitive thinking continue?", PERSIST),
    ("everyday", "It was still going round at 3am.",
     PERSIST + [R + "intrusiveness"]),
    ("formal", "How long does it take to return to a usual emotional state?",
     [E + "recovery-after-emotional-events"]),
    ("everyday", "I was still shaken the whole next day.",
     [E + "recovery-after-emotional-events", E + "emotional-persistence"]),
    ("formal", "How strong are the emotional reactions?",
     [E + "emotional-intensity"]),
    ("everyday", "Tiny things set me off.",
     [E + "sensitivity-to-emotional-triggers"]),
    ("formal", "What events usually start rumination?",
     [R + "trigger-or-context"]),
    ("everyday", "Hours after the meeting I kept replaying what I said.",
     [R + "post-event-rumination", S + "post-event-processing"]),
    ("formal", "How much does criticism affect a person?",
     [S + "criticism-sensitivity"]),
    ("everyday", "One bad comment and I feel awful.",
     [S + "criticism-sensitivity",
      S + "emotional-reactivity-to-social-feedback"]),
    ("formal", "Avoiding situations because of fear of judgment",
     [S + "social-avoidance"]),
    ("everyday", "I skip events so nobody can judge me.",
     [S + "social-avoidance"]),
    ("formal", "Expecting other people to react negatively",
     [S + "negative-social-expectations"]),
    ("everyday", "I bet they all think I'm stupid.",
     [S + "perceived-social-judgment", S + "negative-social-expectations"]),
    ("formal", "How likely does the person think the feared outcome is?",
     [W + "perceived-likelihood"]),
    ("everyday", "I'm sure the demo is going to fail.",
     [W + "perceived-likelihood", W + "perceived-threat",
      W + "future-oriented-negative-thinking"]),
    ("formal", "Perceived ability to cope with a feared outcome",
     [W + "perceived-ability-to-cope"]),
    ("everyday", "If it goes wrong I won't be able to handle it.",
     [W + "perceived-ability-to-cope"]),
    ("formal", "What is the difference between worry and rumination?",
     [R + "rumination-and-worry", W + "worry-and-rumination",
      N + "relationship-between-rumination-and-worry"]),
    ("everyday", "I worry about tomorrow and also replay yesterday.",
     [R + "rumination-and-worry", W + "worry-and-rumination",
      N + "relationship-between-rumination-and-worry"]),
]


def evaluate(model, passages):
    def encode(texts):
        return model.encode(texts, convert_to_numpy=True,
                            normalize_embeddings=True,
                            show_progress_bar=False)

    matrix = encode([p["content"] for p in passages])
    queries = encode([query for _, query, _ in CASES])
    rows = []

    for (style, query, expected), vector in zip(CASES, queries):
        order = np.argsort(matrix @ vector)[::-1]
        ranked = [passages[int(i)]["passage_id"] for i in order]
        ranks = [ranked.index(i) + 1 for i in expected if i in ranked]
        rows.append((style, query, min(ranks) if ranks else None, ranked[:3]))

    return rows


def summary(rows, style=None):
    chosen = [r for r in rows if style is None or r[0] == style]
    total = len(chosen)
    hit1 = sum(1 for r in chosen if r[2] == 1)
    hit3 = sum(1 for r in chosen if r[2] and r[2] <= 3)
    mrr = sum(1 / r[2] for r in chosen if r[2]) / total

    return (f"hit@1 {hit1:>2}/{total}   hit@3 {hit3:>2}/{total}   "
            f"MRR {mrr:.3f}")


def main():
    passages = []

    for document in load_documents():
        passages.extend(split_into_passages(document))

    known = {p["passage_id"] for p in passages}
    expected = {i for _, _, ids in CASES for i in ids}

    print(f"Passages in index: {len(passages)}")

    if expected - known:
        print("Expected IDs not found (check headings):")
        for item in sorted(expected - known):
            print("  ", item)

    for name, source, options in (
        ("PROJECT (fine-tuned)", str(PROJECT_MODEL),
         {"local_files_only": True}),
        ("BASE all-mpnet-base-v2", BASE_MODEL, {}),
    ):
        rows = evaluate(SentenceTransformer(source, **options), passages)

        print(f"\n=== {name} ===")
        print("all      ", summary(rows))
        print("formal   ", summary(rows, "formal"))
        print("everyday ", summary(rows, "everyday"))
        print("Queries with no expected passage in the top 3:")

        for _, query, rank, top in rows:
            if not rank or rank > 3:
                print(f"  {query!r} (best expected rank: {rank})")
                print(f"      top result: {top[0]}")


if __name__ == "__main__":
    main()
