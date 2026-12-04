"""
Passages that describe the chatbot or give general rules are not research
content. They are kept in the files for people to read, but they are left
out of the search index so they cannot fill the top results.
"""

import re

DESIGN_TEXT = re.compile(
    r"#(purpose|introduction|interpretation|scientific-interpretation|"
    r"important-interpretation-rule|safety-and-interpretation|"
    r"main-design-principle|behavioral-evidence-representation|"
    r"behavioral-evidence-is-not.*|why-multiple-attributes-matter|"
    r"what-rag-should.*|rag-grounding|adaptive-.*|example.*|"
    r"role-in-the-adaptive.*|"
    r"relationship-to-(the-)?(adaptive|rag|neuroticism-(prediction-)?model).*)$"
)

# Set to False to put design text back in the index (for comparison).
EXCLUDE_DESIGN_TEXT = True


def is_design_text(passage_id):
    return bool(DESIGN_TEXT.search(str(passage_id)))


def keep_passage(passage):
    """False for a passage that should not be searched."""

    return not (
        EXCLUDE_DESIGN_TEXT and is_design_text(passage.get("passage_id", ""))
    )
