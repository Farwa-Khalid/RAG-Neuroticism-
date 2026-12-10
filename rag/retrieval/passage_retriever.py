"""
Passage-level knowledge retriever.

Splits Markdown documents into sections and ranks
individual sections using keyword overlap.

split_into_passages() is used by the live semantic retriever.
retrieve_passages() is the keyword baseline for evaluation; it searches
the same filtered passages as the semantic retriever, so the two can be
compared fairly.
"""

import re
from rag.retrieval.knowledge_retriever import load_documents, tokenize
from rag.retrieval.passage_filter import keep_passage


# Sections that only list references are not knowledge.
EXCLUDED_HEADINGS = {
    "source",
    "sources",
    "references",
    "bibliography",
    "sources and references",
    "references and sources",
}


def _without_number(heading):
    """Turn "14. Source" into "Source"."""

    return re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", heading.strip())


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def split_into_passages(document):
    """
    Split a Markdown document at second-level headings.

    Title-only and reference sections are left out. Every passage carries
    the document title, and its ID comes from the file name and heading,
    so editing or reordering other sections does not change it.
    """

    content = document["content"]
    source = document["source"]

    title_match = re.search(r"(?m)^#[ \t]+(.+)$", content)
    title = title_match.group(1).strip() if title_match else ""

    # Split before headings such as: ## 1. What Is Worry?
    sections = re.split(r"(?m)(?=^##\s+)", content)

    passages = []
    used_ids = {}

    for section in sections:
        section = section.strip()

        if not section:
            continue

        # Extract the heading, if one exists.
        heading_match = re.match(r"^##\s+(.+)", section)
        heading = (
            _without_number(heading_match.group(1))
            if heading_match else ""
        )

        if heading.lower().rstrip(":") in EXCLUDED_HEADINGS:
            continue

        # Skip sections that hold headings but no actual text.
        body = "\n".join(
            line for line in section.splitlines()
            if not line.lstrip().startswith("#")
        )

        if not tokenize(body):
            continue

        base_id = f"{source}#{_slug(heading) or 'introduction'}"
        used_ids[base_id] = used_ids.get(base_id, 0) + 1

        passage_id = (
            base_id if used_ids[base_id] == 1
            else f"{base_id}-{used_ids[base_id]}"
        )

        if title and heading_match:
            section = f"# {title}\n\n{section}"

        passages.append({
            "source": source,
            "passage_id": passage_id,
            "content": section,
        })

    return passages



def retrieve_passages(query, top_k=3):
    """Return the top matching sections from the knowledge base."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    documents = load_documents()
    passages = []

    for document in documents:
        passages.extend(split_into_passages(document))

    # Same passage set as the semantic retriever (design text removed).
    passages = [passage for passage in passages if keep_passage(passage)]

    ranked = []

    for passage in passages:
        passage_tokens = tokenize(passage["content"])
        overlap = query_tokens & passage_tokens

        if not overlap:
            continue

        score = len(overlap) / len(query_tokens)

        ranked.append({
            **passage,
            "score": round(score, 4),
        })

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return ranked[:top_k]


if __name__ == "__main__":
    query = (
        "How difficult is it to shift attention away "
        "from repetitive worry?"
    )

    results = retrieve_passages(query, top_k=3)

    print("QUERY:", query)
    print("=" * 70)

    for rank, result in enumerate(results, start=1):
        print(f"\nRESULT {rank}")
        print("Source:", result["source"])
        print("Passage ID:", result["passage_id"])
        print("Score:", result["score"])
        print("Passage:")
        print(result["content"][:700])
        print("-" * 70)