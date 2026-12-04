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
    Find missing evidence
          ↓
    Select highest-priority evidence
          ↓
    Return a question objective
"""


# ============================================================
# 1. Evidence priorities
# ============================================================

EVIDENCE_PRIORITIES = {
    "detected": 1,
    "temporal_orientation": 2,
    "trigger": 3,
    "content": 3,
    "frequency": 4,
    "intensity": 5,
    "persistence": 6,
    "controllability": 7,
    "switching_difficulty": 8,
    "functional_impact": 9,
    "recovery": 10,
    "sensitivity": 11,
    "repetition": 4,
    "negative_expectation": 3,
    "self_doubt": 3,
    "perceived_judgment": 4,
    "self_criticism": 4,
    "criticism_sensitivity": 5,
    "perceived_inadequacy": 5,
    "avoidance": 9,
}

# Tuples keep the question order the same on every run.
ASSESSMENT_ATTRIBUTES = {

    "worry": (
        "temporal_orientation",
        "content",
        "repetition",
        "frequency",
        "persistence",
        "controllability",
    ),

    "rumination": (
        "temporal_orientation",
        "content",
        "repetition",
        "frequency",
        "persistence",
        "controllability",
    ),

    "emotional_reactivity": (
        "trigger",
        "sensitivity",
        "intensity",
        "persistence",
        "controllability",
        "recovery",
        "functional_impact",
    ),

    "social_evaluation": (
        "negative_expectation",
        "perceived_judgment",
        "criticism_sensitivity",
        "persistence",
        "controllability",
        "avoidance",
    ),

    "stress_vulnerability": (
        "trigger",
        "persistence",
        "recovery",
        "functional_impact",
    ),

    "negative_self_evaluation": (
        "self_doubt",
        "self_criticism",
        "perceived_inadequacy",
        "persistence",
        "controllability",
        "functional_impact",
    ),

    # Used only when no more specific construct is detected.
    "repetitive_negative_thinking": (
        "repetition",
        "persistence",
        "controllability",
        "switching_difficulty",
        "functional_impact",
    ),
}



CONSTRUCT_SPECIFICITY = {
    "social_evaluation": 1,
    "rumination": 1,
    "emotional_reactivity": 1,
    "stress_vulnerability": 1,
    "negative_self_evaluation": 1,

    "worry": 2,

    "repetitive_negative_thinking": 3,
}

# ============================================================
# 2. Construct-specific priorities
# ============================================================

CONSTRUCT_PRIORITY = {
    # Specific forms of repetitive negative thinking
    "worry": 1,
    "rumination": 1,

    # More specific behavioral domains
    "social_evaluation": 2,
    "emotional_reactivity": 2,
    "stress_vulnerability": 2,
    "negative_self_evaluation": 2,

    # Broad cross-cutting construct
    "repetitive_negative_thinking": 3,
}


# ============================================================
# 3. Find missing evidence
# ============================================================

def find_missing_evidence(state):
    """
    Find attributes that are still unknown.

    None means that we do not currently have evidence
    about that attribute.

    Returns:
        List of dictionaries describing missing evidence.
    """

    missing = []

    constructs = state.get("constructs", {})

    for construct, attributes in constructs.items():

        for attribute, value in attributes.items():

            if value is None:

                missing.append({
                    "construct": construct,
                    "attribute": attribute,
                    "priority": EVIDENCE_PRIORITIES.get(
                        attribute,
                        100
                    ),
                    "construct_priority": CONSTRUCT_PRIORITY.get(
                        construct,
                        100
                    ),
                })

    return missing


# ============================================================
# 4. Sort missing evidence
# ============================================================

def rank_missing_evidence(missing):
    """
    Rank missing evidence according to:

        1. Construct importance
        2. Attribute importance

    Lower numbers mean higher priority.
    """

    return sorted(
        missing,
        key=lambda item: (
            item["construct_priority"],
            item["priority"]
        )
    )


# ============================================================
# 5. Select next evidence objective
# ============================================================

def select_next_evidence(state):
    """
    Select the highest-priority missing core assessment attribute.

    Only attributes listed in ASSESSMENT_ATTRIBUTES are eligible.
    Optional state attributes are ignored.

    Objectives already recorded in conversation["skipped_objectives"]
    are ignored without changing their actual evidence values.
    """

    constructs = state.get("constructs", {})
    conversation = state.get("conversation", {})

    skipped_objectives = set(
        conversation.get("skipped_objectives", [])
    )

    detected_constructs = []

    # 1. Find confirmed constructs or constructs
    # with established assessment evidence.
    for construct, attributes in constructs.items():

        detected = attributes.get("detected")

        approved_attributes = ASSESSMENT_ATTRIBUTES.get(
            construct,
            ()
        )

        has_known_evidence = any(
            attributes.get(attribute) is not None
            for attribute in approved_attributes
        )

        if detected is True:
            detected_constructs.append(construct)

        elif detected is not False and has_known_evidence:
            detected_constructs.append(construct)

    # 2. Ignore broad RNT when a specific construct exists.
    specific_constructs = {
        "worry",
        "rumination",
        "emotional_reactivity",
        "social_evaluation",
        "stress_vulnerability",
        "negative_self_evaluation",
    }

    if any(
        construct in detected_constructs
        for construct in specific_constructs
    ):
        detected_constructs = [
            construct
            for construct in detected_constructs
            if construct != "repetitive_negative_thinking"
        ]

    # 3. Stop if nothing has been detected.
    if not detected_constructs:
        return None

    # 4. Rank constructs by specificity and priority.
    detected_constructs.sort(
        key=lambda construct: (
            CONSTRUCT_SPECIFICITY.get(construct, 100),
            CONSTRUCT_PRIORITY.get(construct, 100),
        )
    )

    # 5. Find missing approved assessment attributes.
    for construct in detected_constructs:

        attributes = constructs[construct]

        # Only explicitly approved attributes can be assessed.
        approved_attributes = ASSESSMENT_ATTRIBUTES.get(
            construct,
            set()
        )

        missing_attributes = []

        for attribute in approved_attributes:

            value = attributes.get(attribute)

            objective_key = f"{construct}.{attribute}"

            # Ignore objectives already skipped.
            if objective_key in skipped_objectives:
                continue

            # None means evidence has not been established.
            if value is None:
                missing_attributes.append({
                    "construct": construct,
                    "attribute": attribute,
                    "priority": EVIDENCE_PRIORITIES.get(
                        attribute, 100
                    ),
                    "construct_priority": CONSTRUCT_PRIORITY.get(
                        construct, 100
                    ),
                })

        # 6. Select the highest-priority missing attribute.
        if missing_attributes:
            ranked = rank_missing_evidence(
                missing_attributes
            )

            selected = ranked[0]

            selected["objective"] = describe_evidence_objective(
                selected
            )

            return selected

    # No eligible missing objectives remain.
    return None

    # --------------------------------------------------------
    # 7. No missing evidence
    # --------------------------------------------------------

    return None
# ============================================================
# 6. Human-readable objective
# ============================================================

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

    descriptions = {

        ("worry", "temporal_orientation"):
            "Determine whether the worry is mainly about the past, present, or future.",

        ("worry", "trigger"):
            "Identify what typically triggers the worry.",

        ("worry", "frequency"):
            "Determine how often the worry occurs.",

        ("worry", "intensity"):
            "Determine how intense the worry feels.",

        ("worry", "persistence"):
            "Determine how long the worry tends to continue.",

        ("worry", "controllability"):
            "Determine how easy or difficult it is to control the worry.",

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

        ("worry", "content"):
            "Clarify what the person is worrying about.",

        ("worry", "repetition"):
            "Determine whether the same worry or thought keeps returning.",

        ("rumination", "content"):
            "Clarify what the repeated thinking is about.",

        ("rumination", "repetition"):
            "Determine whether the same thought or memory keeps returning.",

        ("rumination", "temporal_orientation"):
            "Determine whether the repeated thinking is mainly about the past, present, or future.",

        ("emotional_reactivity", "controllability"):
            "Determine how difficult it is to manage the emotional reaction.",

        ("emotional_reactivity", "persistence"):
            "Determine how long the emotional reaction tends to continue.",

        ("emotional_reactivity", "functional_impact"):
            "Determine whether emotional reactions interfere with daily functioning.",

        ("stress_vulnerability", "trigger"):
            "Identify situations or demands that bring on stress.",

        ("stress_vulnerability", "persistence"):
            "Determine how long the stress tends to continue.",

        ("stress_vulnerability", "functional_impact"):
            "Determine whether stress interferes with daily functioning.",

        ("rumination", "trigger"):
            "Identify what event or situation usually starts the rumination.",

        ("rumination", "persistence"):
            "Determine how long the repeated thinking continues.",

        ("rumination", "frequency"):
            "Determine how often the repeated thinking occurs.",

        ("rumination", "controllability"):
            "Determine how difficult it is to stop the repeated thinking.",

        ("emotional_reactivity", "trigger"):
            "Identify situations that produce strong emotional reactions.",

        ("emotional_reactivity", "intensity"):
            "Determine how strongly the person reacts emotionally.",

        ("emotional_reactivity", "recovery"):
            "Determine how quickly the person returns to their normal emotional state.",
        ("emotional_reactivity", "sensitivity"):
            "Determine how easily the person experiences strong emotional reactions compared with their usual responses.",

        ("social_evaluation", "perceived_judgment"):
            "Determine whether the person feels that others are judging them.",

        ("social_evaluation", "persistence"):
            "Determine how long the concern about being judged continues.",

        ("social_evaluation", "controllability"):
            "Determine how difficult it is to manage the concern about being judged.",

        ("negative_self_evaluation", "persistence"):
            "Determine how long the self-critical thoughts continue.",

        ("negative_self_evaluation", "controllability"):
            "Determine how difficult it is to manage the self-critical thoughts.",

        ("negative_self_evaluation", "functional_impact"):
            "Determine whether self-critical thoughts interfere with daily functioning.",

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

        ("social_evaluation", "negative_expectation"):
            "Determine whether the person expects negative judgment from others.",

        ("social_evaluation", "criticism_sensitivity"):
            "Determine how strongly criticism affects the person.",

        ("social_evaluation", "avoidance"):
            "Determine whether fear of judgment causes avoidance.",

        ("stress_vulnerability", "perceived_stress"):
            "Determine how strongly stressful situations are experienced.",

        ("stress_vulnerability", "perceived_coping"):
            "Determine how capable the person feels of coping with stress.",

        ("stress_vulnerability", "recovery"):
            "Determine how quickly the person recovers after stressful situations.",

        ("negative_self_evaluation", "self_doubt"):
            "Determine whether the person doubts their own abilities.",

        ("negative_self_evaluation", "self_criticism"):
            "Determine how strongly the person criticizes themselves.",

        ("negative_self_evaluation", "perceived_inadequacy"):
            "Determine whether the person frequently feels inadequate.",
    }

    return descriptions.get(
        (construct, attribute),
        f"Collect information about {attribute} for {construct}."
    )


# ============================================================
# 7. Main controller function
# ============================================================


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
        "objective": describe_evidence_objective(objective),
    }

# ============================================================
# 8. Test
# ============================================================

if __name__ == "__main__":

    from rag.assessment.assessment_state import create_assessment_state

    state = create_assessment_state()

    print("=" * 60)
    print("INITIAL ASSESSMENT")
    print("=" * 60)

    next_objective = get_next_assessment_objective(state)

    print("\nNEXT OBJECTIVE:")
    print(next_objective)