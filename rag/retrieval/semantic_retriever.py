"""
Semantic passage retriever for the AI Behavioural Analysis Platform.

Uses the existing local MPNet model to retrieve knowledge-base
passages according to cosine similarity.

Loading:
    The model is loaded on first use, not when this file is imported.
    If it cannot be loaded (missing folder, broken files), importing
    still works: retrieval raises RetrievalUnavailable, the conversation
    engine catches it, and the chatbot continues without passages.

    Call warm_up() once when the server starts so the first user does
    not wait for the model and the passage embeddings.
"""

import logging
import threading
from pathlib import Path

import numpy as np

from rag.retrieval.knowledge_retriever import load_documents
from rag.retrieval.passage_filter import keep_passage
from rag.retrieval.passage_retriever import split_into_passages

logger = logging.getLogger(__name__)

# Resolve paths from this file, not from the terminal's current directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "neuroticism_module"
    / "mpnet_embedder"
    / "mpnet_embedder"
)


class RetrievalUnavailable(RuntimeError):
    """The embedding model could not be loaded."""


# Loaded on first use. The lock stops two first requests from loading
# the model or building the index at the same time.
_LOCK = threading.Lock()
_MODEL = None
_MODEL_ERROR = None

# Cache passage data and embeddings for reuse.
_CACHED_PASSAGES = None
_CACHED_EMBEDDINGS = None


def get_model():
    """
    Return the local MPNet model, loading it on first use.

    Raises RetrievalUnavailable if it cannot be loaded. The failure is
    remembered, so a broken model is not reloaded on every message;
    restart the server after fixing it.
    """

    global _MODEL, _MODEL_ERROR

    if _MODEL is not None:
        return _MODEL

    with _LOCK:

        if _MODEL is None and _MODEL_ERROR is None:
            try:
                # Imported here so a missing package also only disables
                # retrieval instead of stopping the whole application.
                from sentence_transformers import SentenceTransformer

                # Load the existing model locally. Never download.
                _MODEL = SentenceTransformer(
                    str(MODEL_PATH),
                    local_files_only=True,
                )

            except Exception as error:
                _MODEL_ERROR = f"{type(error).__name__}: {error}"
                logger.error(
                    "Embedding model could not be loaded from %s (%s). "
                    "The chatbot will continue without retrieval.",
                    MODEL_PATH,
                    _MODEL_ERROR,
                )

    if _MODEL is None:
        raise RetrievalUnavailable(_MODEL_ERROR)

    return _MODEL


def __getattr__(name):
    """
    Keep `from rag.retrieval.semantic_retriever import model` working
    for older scripts. The model is still loaded only when asked for.
    """

    if name == "model":
        return get_model()

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_passages():
    """Split all knowledge-base documents into sections."""

    passages = []

    for document in load_documents():
        passages.extend(split_into_passages(document))

    return [passage for passage in passages if keep_passage(passage)]


def get_passage_index():
    """Load and embed passages only once per Python process."""

    global _CACHED_PASSAGES, _CACHED_EMBEDDINGS

    if _CACHED_PASSAGES is not None and _CACHED_EMBEDDINGS is not None:
        return _CACHED_PASSAGES, _CACHED_EMBEDDINGS

    model = get_model()

    with _LOCK:

        # Another request may have built it while we waited.
        if _CACHED_PASSAGES is None or _CACHED_EMBEDDINGS is None:

            passages = load_passages()

            passage_texts = [
                passage["content"] for passage in passages
            ]

            if passage_texts:
                embeddings = model.encode(
                    passage_texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            else:
                dimension = (
                    model.get_sentence_embedding_dimension() or 768
                )
                embeddings = np.empty((0, dimension))

            # Store both together, only after embedding has succeeded.
            _CACHED_PASSAGES, _CACHED_EMBEDDINGS = passages, embeddings

            logger.info("Retrieval index built: %d passages.", len(passages))

    return _CACHED_PASSAGES, _CACHED_EMBEDDINGS


def warm_up():
    """
    Load the model and embed all passages now.

    Returns True when retrieval is ready, False when it is unavailable
    (the chatbot still works without it). Never raises.
    """

    try:
        get_passage_index()
        return True

    except Exception:
        logger.exception("Retrieval warm-up failed.")
        return False


def retrieve_semantic_passages(query, top_k=3):
    """
    Retrieve passages using cosine similarity between embeddings.

    Returns dictionaries containing source, passage_id,
    similarity score, and passage content.

    Raises RetrievalUnavailable when the model cannot be loaded.
    """

    # 1. Validate the query.
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    # 2. Validate the number of results.
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    # 3. Get cached passages and their embeddings.
    passages, passage_embeddings = get_passage_index()

    # 4. Stop if there are no passages.
    if not passages:
        return []

    # 5. Convert the user's query into an embedding.
    query_embedding = get_model().encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # 6. Calculate cosine similarity.
    # Normalized vectors: dot product equals cosine similarity.
    scores = passage_embeddings @ query_embedding

    # 7. Sort passages from highest to lowest similarity.
    ranked_indices = np.argsort(scores)[::-1][:top_k]

    # 8. Build the results.
    results = []

    for index in ranked_indices:
        result = dict(passages[int(index)])
        result["score"] = round(float(scores[index]), 4)
        results.append(result)

    # 9. Return the best-matching passages.
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    query = "How difficult is it to stop worrying?"

    print("QUERY:", query)
    print("=" * 70)

    results = retrieve_semantic_passages(query, top_k=3)

    for rank, result in enumerate(results, start=1):
        print(f"\nRESULT {rank}")
        print("Source:", result["source"])
        print("Passage ID:", result["passage_id"])
        print("Cosine similarity:", result["score"])
        print("Passage:")
        print(result["content"][:600])
        print("-" * 70)