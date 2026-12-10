"""
Passages that describe the chatbot or give general rules are not research
content. They are kept in the files for people to read, but they are left
out of the search index so they cannot fill the top results.

The same filter is used by the semantic retriever and the keyword
baseline (passage_retriever.retrieve_passages), so both search the
same set of passages and can be compared fairly.

Review note (December 2026): the "purpose" sections of rumination.md,
repetitive_negative_thinking.md and social_evaluation.md open with a
definition, and neuroticism_repetitive_thought.md#scientific-interpretation
summarises research. They are excluded by the patterns below; check
whether they should be searchable (see KEEP_ANYWAY).
"""

import re

DESIGN_TEXT = re.compile(
    r"#(purpose|introduction|interpretation|scientific-interpretation|"
    r"important-interpretation-rule|safety-and-interpretation|"
    r"main-design-principle|behavioral-evidence-representation|"
    r"behavioral-evidence-is-not.*|why-multiple-attributes-matter|"
    r"what-rag-should.*|rag-grounding|adaptive-.*|example.*|"
    r"role-in-the-adaptive.*|"
    r"relationship-to-(the-)?(adaptive|rag|neuroticism-(prediction-)?model).*)"
    # A repeated heading gets "-2", "-3" ... in its ID; treat it the same.
    r"(?:-\d+)?$"
)

# Passage IDs that match a design pattern but contain research content
# and should stay searchable. Empty = behaviour unchanged.
KEEP_ANYWAY = set()

# Set to False to put design text back in the index (for comparison).
EXCLUDE_DESIGN_TEXT = True


def is_design_text(passage_id):
    passage_id = str(passage_id)
    return passage_id not in KEEP_ANYWAY and bool(DESIGN_TEXT.search(passage_id))


def keep_passage(passage):
    """False for a passage that should not be searched."""

    return not (
        EXCLUDE_DESIGN_TEXT and is_design_text(passage.get("passage_id", ""))
    )