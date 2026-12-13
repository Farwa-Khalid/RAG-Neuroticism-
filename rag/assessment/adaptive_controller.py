"""
Adaptive Assessment Controller

Purpose:
    Examine the current behavioral assessment state and decide
    what evidence should be collected next.

Important:
    This controller does NOT generate the final question.
    It only decides WHAT information is missing.

Flow:

    Assessment State
          ↓
    Find detected constructs
          ↓
    Find missing approved evidence (skipping skipped objectives)
          ↓
    Select highest-priority evidence
          ↓
    Return a question objective
"""


# ============================================================
# 1. Evidence priorities
# ============================================================

# Lower number = asked earlier.
# NOTE: "detected" is a flag, not an assessable attribute, so it
# has no priority here.

#start with easy, descriptive questions and end with sensitive, interpretive ones.
# That order also roughly tracks how strongly each attribute separates neurotic patterns from normal worry.
EVIDENCE_PRIORITIES = {
    "temporal_orientation": 2,
    "trigger": 3,
    "content": 3,
    "negative_expectation": 3,
    "self_doubt": 3,
    "frequency": 4,
    "repetition": 4,
    "perceived_judgment": 4,
    "self_criticism": 4,
    "intensity": 5,
    "criticism_sensitivity": 5,
    "perceived_inadequacy": 5,
    "persistence": 6,
    "controllability": 7,
    "switching_difficulty": 8,
    "functional_impact": 9,
    "avoidance": 9,
    "recovery": 10,
    "sensitivity": 11,
}

DEFAULT_PRIORITY = 100


# ============================================================
# 2. Approved assessment attributes per construct
# ============================================================

# The question ORDER comes from EVIDENCE_PRIORITIES.
# Tuple order is only used to break ties between attributes that
# have the same priority (Python's sort is stable). Tuples are used
# instead of sets so that tie-breaking is the same on every run.
ASSESSMENT_ATTRIBUTES = {

    "worry": ( #Future-focused repetitive thought
        "temporal_orientation",
        "content", #What the thought is about
        "repetition",
        "frequency",
        "persistence", #How long one episode lasts
        "controllability", #Can you stop it when you try?
    ),

    "rumination": ( #Past-focused repetitive thought
        "temporal_orientation",
        "content",
        "repetition",
        "frequency",
        "persistence",
        "controllability",
    ),

    "emotional_reactivity": ( #How strongly and how long feelings react
        "trigger",
        "sensitivity",
        "intensity",
        "persistence",
        "controllability",
        "recovery",
        "functional_impact", #Does it disrupt daily life?
    ),

    "social_evaluation": ( #Fear of others' judgment
        "negative_expectation",
        "perceived_judgment",
        "criticism_sensitivity",
        "persistence",
        "controllability",
        "avoidance",
    ),

    "stress_vulnerability": ( #How stress affects you
        "trigger",
        "persistence",
        "recovery",
        "functional_impact",
    ),

    "negative_self_evaluation": ( #How you see yourself
        "self_doubt",
        "self_criticism",
        "perceived_inadequacy", #Feeling not good enough compared to others or a standard
        "persistence",
        "controllability",
        "functional_impact",
    ),

    # Used only when no more specific construct is detected.
    "repetitive_negative_thinking": ( #Used when the thinking is clearly repetitive
        "repetition",
        "persistence",
        "controllability",
        "switching_difficulty",
        "functional_impact",
    ),
}

BROAD_CONSTRUCT = "repetitive_negative_thinking"

# Every construct except the broad fallback counts as "specific".
SPECIFIC_CONSTRUCTS = frozenset(
    construct
    for construct in ASSESSMENT_ATTRIBUTES
    if construct != BROAD_CONSTRUCT
)


# ============================================================
# 3. Construct order (single source of truth)
# ============================================================

# Lower number = explored first. Constructs with the same number
# keep the order they appear in the assessment state.
#
# This reproduces the ordering the previous version actually ran
# with (specificity first, then priority), so baseline results do
# not change. To explore worry/rumination first instead, give worry
# a 1 and move the four domain constructs to 2.
CONSTRUCT_ORDER = {
    "rumination": 1,
    "social_evaluation": 2,
    "emotional_reactivity": 2,
    "stress_vulnerability": 2,
    "negative_self_evaluation": 2,
    "worry": 3,

    # Broad cross-cutting construct, always last.
    "repetitive_negative_thinking": 4,
}


# ============================================================
# 4. Shared helpers
# ============================================================

# Returns that construct's attribute tuple, e.g. worry → ("temporal_orientation", "content", ...)
def _approved_attributes(construct):
    """Return the approved attribute tuple for a construct."""
    return ASSESSMENT_ATTRIBUTES.get(construct, ())

# if value None add missing record
def _missing_record(construct, attribute):
    """Build one missing-evidence record."""
    return {
        "construct": construct,
        "attribute": attribute,
        "priority": EVIDENCE_PRIORITIES.get(attribute, DEFAULT_PRIORITY),
        "construct_priority": CONSTRUCT_ORDER.get(construct, DEFAULT_PRIORITY),
    }

# Returns the set of objectives that were skipped, e.g. {"worry.recovery", "social_evaluation.avoidance"}

def _skipped_objectives(state):
    """Return the set of skipped 'construct.attribute' keys."""
    conversation = state.get("conversation", {})
    return set(conversation.get("skipped_objectives", []))


# ============================================================
# 5. Find missing evidence
# ============================================================

# makes the to-do list of evidence the chatbot still has to collect
def find_missing_evidence(state, construct=None):
    """
    Find approved attributes that are still unknown.

    None (or a missing key) means we do not currently have
    evidence about that attribute. Skipped objectives are left out.

    Args:
        state: the assessment state.
        construct: optional; only check this one construct.

    Returns:
        List of missing-evidence records.
    """

    constructs = state.get("constructs", {})
    skipped = _skipped_objectives(state)

    names = [construct] if construct is not None else list(constructs)

    missing = []

    for name in names:

        attributes = constructs.get(name, {})

        for attribute in _approved_attributes(name):

            if f"{name}.{attribute}" in skipped:
                continue

            if attributes.get(attribute) is None:
                missing.append(_missing_record(name, attribute))

    return missing


# ============================================================
# 6. Sort missing evidence
# ============================================================

# takes the to-do list from find_missing_evidence() and puts it in the order the questions should be asked
def rank_missing_evidence(missing):
    """
    Rank missing evidence according to:

        1. Construct order
        2. Attribute priority

    Lower numbers mean higher priority. The sort is stable, so
    ties keep their incoming order.
    """

    return sorted(
        missing,
        key=lambda item: (
            item["construct_priority"],
            item["priority"],
        ),
    )


# ============================================================
# 7. Detect constructs
# ============================================================

# find_detected_constructs decides which constructs the chatbot should explore at all, and in what order.
# find_missing_evidence() only lists gaps,
# so this function supplies the list of constructs worth looking at first
def find_detected_constructs(state):
    """
    Return the constructs that should be assessed, in the order
    they should be explored.

    A construct counts as detected when:
        - detected is True, or
        - detected is not explicitly False AND at least one
          approved attribute already has evidence.

    The broad RNT construct is dropped when any specific
    construct is detected.
    """

    constructs = state.get("constructs", {})

    detected_constructs = []

    for construct, attributes in constructs.items():

        detected = attributes.get("detected")

        has_known_evidence = any(
            attributes.get(attribute) is not None
            for attribute in _approved_attributes(construct)
        )

        if detected is True or (detected is not False and has_known_evidence):
            detected_constructs.append(construct)

    if any(c in SPECIFIC_CONSTRUCTS for c in detected_constructs):
        detected_constructs = [
            c for c in detected_constructs if c != BROAD_CONSTRUCT
        ]

    detected_constructs.sort(
        key=lambda c: CONSTRUCT_ORDER.get(c, DEFAULT_PRIORITY)
    )

    return detected_constructs


# ============================================================
# 8. Select next evidence objective
# ============================================================

# is the controller's final decision. It answers "What should the chatbot ask about next?"
# by combining the three earlier functions and returning exactly one objective, or None
def select_next_evidence(state):
    """
    Select the highest-priority missing approved attribute.

    Constructs are finished one at a time, in CONSTRUCT_ORDER.
    Skipped objectives are ignored without changing their values.

    Returns:
        A missing-evidence record with an "objective" description,
        or None if nothing is left to ask.
    """

    for construct in find_detected_constructs(state):

        missing = find_missing_evidence(state, construct=construct)

        if missing:
            selected = rank_missing_evidence(missing)[0]
            selected["objective"] = describe_evidence_objective(selected)
            return selected

    return None


# ============================================================
# 9. Human-readable objective
# ============================================================

# OBJECTIVE_DESCRIPTIONS is the translation layer between the controller and the LLM. 
# The controller picks a gap like ("worry", "frequency"). This dictionary turns it into a plain-English goal,
# "Determine how often the worry occurs.", which the LLM uses to write the actual question.
OBJECTIVE_DESCRIPTIONS = {

    # --- worry ---
    ("worry", "temporal_orientation"):
        "Determine whether the worry is mainly about the past, present, or future.",
    ("worry", "content"):
        "Clarify what the person is worrying about.",
    ("worry", "repetition"):
        "Determine whether the same worry or thought keeps returning.",
    ("worry", "frequency"):
        "Determine how often the worry occurs.",
    ("worry", "persistence"):
        "Determine how long the worry tends to continue.",
    ("worry", "controllability"):
        "Determine how easy or difficult it is to control the worry.",

    # Not in ASSESSMENT_ATTRIBUTES yet; kept for future expansion.
    ("worry", "trigger"):
        "Identify what typically triggers the worry.",
    ("worry", "intensity"):
        "Determine how intense the worry feels.",
    ("worry", "functional_impact"):
        "Determine whether the worry interferes with daily functioning.",
    ("worry", "switching_difficulty"):
        "Determine how easily the person can shift attention away from the worry.",
    ("worry", "perceived_likelihood"):
        "Explore how likely the person believes the feared outcome is.",
    ("worry", "perceived_severity"):
        "Explore how serious the person believes the feared outcome would be.",
    ("worry", "perceived_coping"):
        "Explore how capable the person feels of handling the feared outcome.",
    ("worry", "negative_outcome"):
        "Identify the negative outcome the person is concerned might happen.",

    # --- rumination ---
    ("rumination", "temporal_orientation"):
        "Determine whether the repeated thinking is mainly about the past, present, or future.",
    ("rumination", "content"):
        "Clarify what the repeated thinking is about.",
    ("rumination", "repetition"):
        "Determine whether the same thought or memory keeps returning.",
    ("rumination", "frequency"):
        "Determine how often the repeated thinking occurs.",
    ("rumination", "persistence"):
        "Determine how long the repeated thinking continues.",
    ("rumination", "controllability"):
        "Determine how difficult it is to stop the repeated thinking.",

    # Not in ASSESSMENT_ATTRIBUTES yet.
    ("rumination", "trigger"):
        "Identify what event or situation usually starts the rumination.",

    # --- emotional_reactivity ---
    ("emotional_reactivity", "trigger"):
        "Identify situations that produce strong emotional reactions.",
    ("emotional_reactivity", "sensitivity"):
        "Determine how easily the person experiences strong emotional reactions compared with their usual responses.",
    ("emotional_reactivity", "intensity"):
        "Determine how strongly the person reacts emotionally.",
    ("emotional_reactivity", "persistence"):
        "Determine how long the emotional reaction tends to continue.",
    ("emotional_reactivity", "controllability"):
        "Determine how difficult it is to manage the emotional reaction.",
    ("emotional_reactivity", "recovery"):
        "Determine how quickly the person returns to their normal emotional state.",
    ("emotional_reactivity", "functional_impact"):
        "Determine whether emotional reactions interfere with daily functioning.",

    # --- social_evaluation ---
    ("social_evaluation", "negative_expectation"):
        "Determine whether the person expects negative judgment from others.",
    ("social_evaluation", "perceived_judgment"):
        "Determine whether the person feels that others are judging them.",
    ("social_evaluation", "criticism_sensitivity"):
        "Determine how strongly criticism affects the person.",
    ("social_evaluation", "persistence"):
        "Determine how long the concern about being judged continues.",
    ("social_evaluation", "controllability"):
        "Determine how difficult it is to manage the concern about being judged.",
    ("social_evaluation", "avoidance"):
        "Determine whether fear of judgment causes avoidance.",

    # --- stress_vulnerability ---
    ("stress_vulnerability", "trigger"):
        "Identify situations or demands that bring on stress.",
    ("stress_vulnerability", "persistence"):
        "Determine how long the stress tends to continue.",
    ("stress_vulnerability", "recovery"):
        "Determine how quickly the person recovers after stressful situations.",
    ("stress_vulnerability", "functional_impact"):
        "Determine whether stress interferes with daily functioning.",

    # Not in ASSESSMENT_ATTRIBUTES yet.
    ("stress_vulnerability", "perceived_stress"):
        "Determine how strongly stressful situations are experienced.",
    ("stress_vulnerability", "perceived_coping"):
        "Determine how capable the person feels of coping with stress.",

    # --- negative_self_evaluation ---
    ("negative_self_evaluation", "self_doubt"):
        "Determine whether the person doubts their own abilities.",
    ("negative_self_evaluation", "self_criticism"):
        "Determine how strongly the person criticizes themselves.",
    ("negative_self_evaluation", "perceived_inadequacy"):
        "Determine whether the person frequently feels inadequate.",
    ("negative_self_evaluation", "persistence"):
        "Determine how long the self-critical thoughts continue.",
    ("negative_self_evaluation", "controllability"):
        "Determine how difficult it is to manage the self-critical thoughts.",
    ("negative_self_evaluation", "functional_impact"):
        "Determine whether self-critical thoughts interfere with daily functioning.",

    # --- repetitive_negative_thinking ---
    ("repetitive_negative_thinking", "repetition"):
        "Determine whether the same negative thoughts keep returning.",
    ("repetitive_negative_thinking", "persistence"):
        "Determine how long the repetitive negative thinking continues.",
    ("repetitive_negative_thinking", "controllability"):
        "Determine how difficult it is to control the repetitive negative thinking.",
    ("repetitive_negative_thinking", "switching_difficulty"):
        "Determine how difficult it is to shift attention away from the negative thoughts.",
    ("repetitive_negative_thinking", "functional_impact"):
        "Determine whether repetitive negative thinking interferes with daily functioning.",
}


# Converts a selected gap into a plain-English goal for the LLM.
def describe_evidence_objective(objective):
    """
    Convert an evidence objective into a human-readable
    description.

    This is NOT the final chatbot question.
    """

    if objective is None:
        return "No additional evidence is currently required."

    construct = objective["construct"]
    attribute = objective["attribute"]

    return OBJECTIVE_DESCRIPTIONS.get(
        (construct, attribute),
        f"Collect information about {attribute} for {construct}.",
    )


# ============================================================
# 10. Main controller function
# ============================================================

# This is the only function the outside world needs to call: your ml_api.py, the conversation engine, and tests.
def get_next_assessment_objective(state):
    """
    Return the next eligible assessment objective,
    or None if no objective remains.
    """

    objective = select_next_evidence(state)

    if objective is None:
        return None

    return {
        "construct": objective["construct"],
        "attribute": objective["attribute"],
        "priority": objective["priority"],
        "objective": objective["objective"],
    }


# ============================================================
# 11. Test
# ============================================================
# Run from the project root:
#     python -m rag.assessment.<this_module_name>

if __name__ == "__main__":

    from rag.assessment.assessment_state import create_assessment_state

    state = create_assessment_state()

    print("=" * 60)
    print("INITIAL ASSESSMENT")
    print("=" * 60)

    next_objective = get_next_assessment_objective(state)

    print("\nNEXT OBJECTIVE:")
    print(next_objective)