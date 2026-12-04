"""Read-only retrieval diagnostic. Run from the project root."""
import re
import sys

sys.dont_write_bytecode = True

from rag.retrieval.semantic_retriever import (
    model, load_passages, retrieve_semantic_passages,
)

PROBES = {
    "direct": "How difficult is it to stop worrying?",
    "colloquial": "It was still going round at 3am.",
    "contextual": "Repetitive thoughts after a presentation, late at night.",
    "short": "Same as always.",
    "positive": "I felt proud and slept well.",
    "off_topic": "How do I cook rice?",
}

limit = model.max_seq_length
passages = load_passages()
print(f"max_seq_length: {limit} | passages: {len(passages)}\n")

print("source | id | tokens | flags | first line")
for p in passages:
    text = p["content"]
    n = len(model.tokenizer(text, truncation=False)["input_ids"])
    lines = text.splitlines()
    first = next((l for l in lines if l.startswith("## ")), lines[0])
    body = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    flags = []
    if limit and n > limit:
        flags.append(f"TRUNCATED({n - limit})")
    if not body:
        flags.append("HEADING_ONLY")
    if re.search(r"(?i)^#+.*\b(references?|sources?|bibliography)\b", first):
        flags.append("REFERENCE?")
    if re.search(r"(?m)^###", text):
        flags.append("HAS_SUBSECTIONS")
    print(f"{p['source']} | {p['passage_id']} | {n} | {','.join(flags) or '-'} | {first[:60]}")

for name, query in PROBES.items():
    print(f"\n[{name}] {query}")
    for r in retrieve_semantic_passages(query, top_k=5):
        print(f"  {r['score']:.4f}  {r['source']} #{r['passage_id']}  ")
