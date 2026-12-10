"""
Passage report: what the chatbot can and cannot retrieve.

For every passage in the knowledge base it shows whether the filter
keeps or excludes it, its length in characters and model tokens, and
whether it is too long for the embedding model to read in full.

Run from the project root:
    python -m rag.tests.passage_report > passage_report.txt
"""

import sys

from rag.retrieval.knowledge_retriever import KNOWLEDGE_BASE_DIR, load_documents
from rag.retrieval.passage_filter import keep_passage
from rag.retrieval.passage_retriever import split_into_passages


def main():
    # Windows terminals often cannot print every character; use UTF-8.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    bom_files = [
        path.name
        for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.md"))
        if path.read_bytes().startswith(b"\xef\xbb\xbf")
    ]

    print("Files starting with an invisible BOM marker:",
          ", ".join(bom_files) or "none")
    print()

    try:
        from rag.retrieval.semantic_retriever import model
        tokenizer = model.tokenizer
        max_tokens = model.max_seq_length
    except Exception as error:
        print(f"(Model not loaded, token counts skipped: {error})\n")
        tokenizer, max_tokens = None, None

    print(f"Model reads at most {max_tokens} tokens per passage.\n")
    print(f"{'STATUS':9} {'CHARS':>6} {'TOKENS':>7}  PASSAGE ID  |  FIRST LINE OF TEXT")
    print("-" * 110)

    kept = excluded = too_long = 0

    for document in load_documents():
        for passage in split_into_passages(document):

            keep = keep_passage(passage)
            kept += keep
            excluded += not keep

            tokens = (
                len(tokenizer.tokenize(passage["content"]))
                if tokenizer else None
            )
            cut = bool(tokens and max_tokens and tokens > max_tokens)
            too_long += cut and keep

            first_line = next(
                (
                    line.strip() for line in passage["content"].splitlines()
                    if line.strip()
                    and not line.lstrip("﻿ \t").startswith("#")
                ),
                "",
            )[:60]

            status = "KEPT" if keep else "EXCLUDED"
            flag = "  <-- CUT" if cut else ""

            print(
                f"{status:9} {len(passage['content']):6} "
                f"{tokens if tokens is not None else '-':>7}  "
                f"{passage['passage_id']}  |  {first_line}{flag}"
            )

    print("-" * 110)
    print(f"Kept: {kept}   Excluded: {excluded}   "
          f"Kept but too long for the model: {too_long}")


if __name__ == "__main__":
    main()