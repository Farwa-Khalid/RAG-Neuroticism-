"""
Build retrieval from BOTH the assessment objective and the user's words.

The two searches run separately and their similarity scores are combined,
so a long reply cannot completely drown out the objective.
"""

# Provisional weights. The first baseline showed that adding the user's
# words to the objective search made first-place hits worse, so the
# objective now counts more. Confirm with:
#     python rag/evaluation/run_baseline.py weights
OBJECTIVE_WEIGHT = 0.8
USER_WEIGHT = 0.2

# Replies shorter than this ("daily", "yes") are too thin to search with.
MIN_REPLY_WORDS = 4

# Large enough to score every passage in this knowledge base.
ALL_PASSAGES = 1000


def build_user_query(latest_reply=None, current_topic=None):
    """Return the user's part of the query, or None."""

    parts = []

    if isinstance(current_topic, str) and current_topic.strip():
        parts.append(current_topic.strip())

    if (
        isinstance(latest_reply, str)
        and len(latest_reply.split()) >= MIN_REPLY_WORDS
    ):
        parts.append(latest_reply.strip())

    return ". ".join(parts) or None


def retrieve_for_objective(retrieve, objective_text, user_text=None, top_k=3,
                           objective_weight=None):
    """
    Rank passages for an objective, adjusted by what the user said.

    Args:
        retrieve: function(query, top_k) returning scored passages.
        objective_text: what the controller wants to find out, or None.
        user_text: the user's own words, or None.
        top_k: number of passages to return.
        objective_weight: share of the score from the objective (0 to 1).
    """

    if objective_weight is None:
        objective_weight = OBJECTIVE_WEIGHT

    if (
        isinstance(objective_weight, bool)
        or not isinstance(objective_weight, (int, float))
        or not 0.0 <= objective_weight <= 1.0
    ):
        raise ValueError("objective_weight must be between 0 and 1")

    if not objective_text or not user_text:
        query = objective_text or user_text

        return retrieve(query, top_k=top_k) if query else []

    combined = {}

    for query, weight in (
        (objective_text, objective_weight),
        (user_text, 1.0 - objective_weight),
    ):
        for passage in retrieve(query, top_k=ALL_PASSAGES):

            key = passage.get("passage_id") or passage.get("content")

            entry = combined.setdefault(key, {**passage, "score": 0.0})
            entry["score"] += weight * passage.get("score", 0.0)

    ranked = sorted(
        combined.values(),
        key=lambda item: item["score"],
        reverse=True,
    )[:top_k]

    for item in ranked:
        item["score"] = round(item["score"], 4)

    return ranked