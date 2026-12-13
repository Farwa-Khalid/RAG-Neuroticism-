"""
assessment_state.py

Maintains the current behavioral evidence collected during
the adaptive neuroticism assessment.

This file does NOT:
- generate questions
- retrieve RAG documents
- call an LLM
- make a diagnosis
- calculate a new neuroticism score

Its responsibility is to maintain the assessment state.
"""

from copy import deepcopy
from typing import Any, Dict, Optional


# ============================================================
# 1. VALID EVIDENCE STATES
# ============================================================

EVIDENCE_STATES = {
    "known",
    "unknown",
    "uncertain",
}


# ============================================================
# 2. BEHAVIORAL CONSTRUCTS AND THEIR ATTRIBUTES
# ============================================================

# Every attribute that CAN be stored. The adaptive controller only
# asks about a subset of these (its ASSESSMENT_ATTRIBUTES).
CONSTRUCTS = {

    "repetitive_negative_thinking": [
        "detected",
        "negative_content",
        "repetition",
        "persistence",
        "controllability",
        "switching_difficulty",
        "functional_impact",
        "context",
        "content",
    ],

    "worry": [
        "detected",
        "temporal_orientation",
        "negative_outcome",
        "content",
        "repetition",
        "frequency",
        "persistence",
        "controllability",
        "switching_difficulty",
        "perceived_likelihood",
        "perceived_severity",
        "perceived_coping",
        "functional_impact",
    ],

    "rumination": [
        "detected",
        "temporal_orientation",
        "content",
        "trigger",
        "repetition",
        "frequency",
        "persistence",
        "controllability",
        "switching_difficulty",
        "self_focus",
        "post_event_thinking",
        "functional_impact",
    ],

    "emotional_reactivity": [
        "detected",
        "trigger",
        "sensitivity",
        "intensity",
        "persistence",
        "recovery",
        "controllability",
        "functional_impact",
        "repeated_pattern",
    ],

    "social_evaluation": [
        "detected",
        "context",
        "negative_expectation",
        "perceived_judgment",
        "criticism_sensitivity",
        "emotional_reactivity",
        "avoidance",
        "post_event_thinking",
        "persistence",
        "controllability",
    ],

    "stress_vulnerability": [
        "detected",
        "trigger",
        "perceived_stress",
        "feeling_overwhelmed",
        "perceived_coping",
        "coping_difficulty",
        "recovery",
        "persistence",
        "functional_impact",
        "repeated_pattern",
    ],

    "negative_self_evaluation": [
        "detected",
        "trigger",
        "self_doubt",
        "self_criticism",
        "perceived_failure",
        "perceived_inadequacy",
        "persistence",
        "controllability",
        "emotional_reactivity",
        "functional_impact",
    ],
}


# Attributes with fixed values. Two different known answers conflict.
# Free-text attributes are simply updated by the newer description.
CONFLICT_ATTRIBUTES = {
    "detected",
    "repetition",
    "temporal_orientation",
    "controllability",
    "switching_difficulty",
}

# Attributes the extractor may use to name the current topic,
# checked in this order.
TOPIC_ATTRIBUTES = ("content", "trigger", "context")


# ============================================================
# 3. HELPERS
# ============================================================

# It stops empty extractor output from overwriting collected evidence,
# while still treating False and 0 as real answers, 
# so missing information never erases what the person already said.
def _is_empty_value(value: Any) -> bool:
    """
    True when a value carries no evidence.

    Extractors often return null, "" or [] for fields they found
    nothing for. These must never overwrite collected evidence.
    Note: False and 0 ARE evidence (e.g. detected=False).
    """

    if value is None:
        return True

    if isinstance(value, str) and not value.strip():
        return True

    if isinstance(value, (list, dict, tuple, set)) and len(value) == 0:
        return True

    return False


# ============================================================
# 4. CREATE A NEW ASSESSMENT STATE
# ============================================================

def create_assessment_state() -> Dict[str, Any]:
    """
    Create a completely new assessment state.

    At the beginning, all behavioral evidence is None because
    we have not collected any information yet.
    """

    constructs = {}

    for construct, attributes in CONSTRUCTS.items():

        constructs[construct] = {
            attribute: None
            for attribute in attributes
        }

    return {
        "constructs": constructs,

        "conversation": {
            "turn_count": 0,
            "recent_responses": [],
            "current_topic": None,
            # Construct the current topic belongs to (e.g. "worry").
            "current_concern": None,
            # "construct.attribute" keys the controller must not ask again.
            "skipped_objectives": [],
        },

        "model_output": {
            "neurotic_probability": None,
            "non_neurotic_probability": None,
            "confidence": None,
        },

        "evidence_history": [],
    }


# ============================================================
# 5. VALIDATE CONSTRUCT
# ============================================================

def _validate_construct(construct: str) -> None:
    """
    Make sure the construct exists in our schema.
    """

    if construct not in CONSTRUCTS:

        raise ValueError(
            f"Unknown construct: '{construct}'. "
            f"Valid constructs: {list(CONSTRUCTS.keys())}"
        )


# ============================================================
# 6. VALIDATE ATTRIBUTE
# ============================================================

def _validate_attribute(
    construct: str,
    attribute: str,
) -> None:
    """
    Make sure the attribute belongs to the selected construct.
    """

    _validate_construct(construct)

    if attribute not in CONSTRUCTS[construct]:

        raise ValueError(
            f"Unknown attribute '{attribute}' "
            f"for construct '{construct}'. "
            f"Valid attributes: {CONSTRUCTS[construct]}"
        )


# ============================================================
# 7. UPDATE ONE PIECE OF EVIDENCE
# ============================================================

# Every piece of evidence goes through one function.
# It validates the attribute, refuses to store empty values as known,
# turns contradictory answers into uncertain ones so the chatbot asks again,
# and logs everything with its turn number.
# Only confirmed evidence drives the next question; the full history is kept for transparency.
def update_evidence(
    state: Dict[str, Any],
    construct: str,
    attribute: str,
    value: Any,
    evidence_state: str = "known",
    source_turn: Optional[int] = None,
    confidence: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Add or update one behavioral evidence attribute.

    Only "known" evidence is stored in the current state.
    Uncertain and unknown evidence is kept in evidence_history
    only, so the adaptive controller still treats it as missing.

    An empty value (None, "", []) can never be "known": it is
    recorded as "unknown" and the stored value is left unchanged.
    """

    # Check that construct + attribute are valid.
    _validate_attribute(construct, attribute)

    # Check evidence state.
    if evidence_state not in EVIDENCE_STATES:

        raise ValueError(
            f"Invalid evidence state: '{evidence_state}'. "
            f"Use: {sorted(EVIDENCE_STATES)}"
        )

    # Check confidence if provided.
    if confidence is not None:

        if not 0 <= confidence <= 1:

            raise ValueError(
                "confidence must be between 0 and 1."
            )

    # An empty value is not evidence, so it cannot be "known".
    if evidence_state == "known" and _is_empty_value(value):
        evidence_state = "unknown"

    conflicts_with = None

    if evidence_state == "known":

        current = state["constructs"][construct][attribute]

        if (
            attribute in CONFLICT_ATTRIBUTES
            and current is not None
            and current != value
        ):
            # Neither answer is treated as confirmed until clarified.
            conflicts_with = current
            evidence_state = "uncertain"
            state["constructs"][construct][attribute] = None

        else:
            state["constructs"][construct][attribute] = value

    # Also keep a history of where this evidence came from.
    evidence_record = {
        "construct": construct,
        "attribute": attribute,
        "value": value,
        "state": evidence_state,
        "source_turn": source_turn,
        "confidence": confidence,
    }

    if conflicts_with is not None:
        evidence_record["conflicts_with"] = conflicts_with

    state["evidence_history"].append(evidence_record)

    return state


# ============================================================
# 8. APPLY EXTRACTOR OUTPUT
# ============================================================

# It's the adapter that takes a whole extraction result,
# discards anything outside the schema or empty, 
# and passes each real finding to update_evidence,
# so one bad field never blocks the rest and the evidence history stays clean
def apply_extracted_evidence(
    state: Dict[str, Any],
    extracted_evidence: Dict[str, Any],
    source_turn: Optional[int] = None,
    confidence: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Add evidence produced by evidence_extractor.py
    into the assessment state.

    Parameters:
        state:
            The current assessment state.

        extracted_evidence:
            Dictionary returned by
            extract_behavioral_evidence().

        source_turn:
            Conversation turn that produced the evidence.

        confidence:
            Confidence assigned to the extracted evidence.

    Empty values (None, "", []) are skipped: they mean the
    extractor found nothing, not that the user said nothing.

    Returns:
        Updated assessment state.
    """

    if not isinstance(extracted_evidence, dict):
        raise TypeError("extracted_evidence must be a dictionary")

    if source_turn is None:
        source_turn = state["conversation"]["turn_count"]

    for construct, attributes in extracted_evidence.items():

        if construct not in CONSTRUCTS:
            continue

        if not isinstance(attributes, dict):
            continue

        for attribute, value in attributes.items():

            if attribute not in CONSTRUCTS[construct]:
                continue

            # Nothing found for this field: keep existing evidence.
            if _is_empty_value(value):
                continue

            update_evidence(
                state=state,
                construct=construct,
                attribute=attribute,
                value=value,
                evidence_state="known",
                source_turn=source_turn,
                confidence=confidence,
            )

    return state


# ============================================================
# 9. GET ONE PIECE OF EVIDENCE
# ============================================================

def get_evidence(
    state: Dict[str, Any],
    construct: str,
    attribute: str,
) -> Any:
    """
    Return the current value of one attribute.
    """

    _validate_attribute(construct, attribute)

    return state["constructs"][construct][attribute]

# the state stores only confirmed values,
# so this function reconstructs the full known/uncertain/unknown status from the evidence history.

def get_evidence_state(
    state: Dict[str, Any],
    construct: str,
    attribute: str,
) -> str:
    """
    Return "known", "uncertain" or "unknown" for one attribute.

    - known:     a value is currently stored.
    - uncertain: the latest history record for it is uncertain
                 (hedged answer or conflict).
    - unknown:   no record, or the latest record is unknown.
    """

    if get_evidence(state, construct, attribute) is not None:
        return "known"

    for record in reversed(state["evidence_history"]):

        if (
            record["construct"] == construct
            and record["attribute"] == attribute
        ):
            if record["state"] == "uncertain":
                return "uncertain"

            if record["state"] == "unknown":
                return "unknown"

            # A "known" record whose value is no longer stored:
            # keep looking at older records.

    return "unknown"


# ============================================================
# 10. FIND UNKNOWN ATTRIBUTES
# ============================================================

# showing which attributes still have no confirmed evidence. 
# The controller uses its own narrower list of approved attributes to choose questions
def get_unknown_attributes(
    state: Dict[str, Any],
    construct: Optional[str] = None,
) -> Dict[str, list]:
    """
    Find attributes that have not been collected yet.

    Checks the FULL schema (CONSTRUCTS), so the result is broader
    than what the adaptive controller asks about.

    If construct is provided, only that construct is checked.
    """

    if construct is not None:

        _validate_construct(construct)

        constructs_to_check = [construct]

    else:

        constructs_to_check = list(CONSTRUCTS.keys())

    unknown = {}

    for current_construct in constructs_to_check:

        unknown[current_construct] = [
            attribute
            for attribute, value
            in state["constructs"][current_construct].items()
            if value is None
        ]

    return unknown


# ============================================================
# 11. FIND UNCERTAIN EVIDENCE
# ============================================================

# reports which attributes are still uncertain now
def get_uncertain_attributes(
    state: Dict[str, Any],
) -> list:
    """
    Return evidence records that were marked uncertain.
    """

    return [
        record
        for record in state["evidence_history"]
        if record["state"] == "uncertain"
    ]


# ============================================================
# 12. SKIPPED OBJECTIVES
# ============================================================

# When the person declines or can't answer,
# the objective is marked as skipped so the chatbot never repeats the question.
def mark_objective_skipped(
    state: Dict[str, Any],
    construct: str,
    attribute: str,
) -> Dict[str, Any]:
    """
    Record that the user skipped this objective, so the adaptive
    controller does not ask it again. The evidence value itself
    is not changed.
    """

    _validate_attribute(construct, attribute)

    conversation = state["conversation"]
    skipped = conversation.setdefault("skipped_objectives", [])

    key = f"{construct}.{attribute}"

    if key not in skipped:
        skipped.append(key)

    return state


# ============================================================
# 13. ADD USER RESPONSE
# ============================================================

# It records each user reply with a turn number
def add_user_response(
    state: Dict[str, Any],
    response: str,
) -> Dict[str, Any]:
    """
    Add a user response to conversation history.

    This function does NOT analyze the response.
    Evidence extraction will be handled separately.
    """

    if not isinstance(response, str):

        raise TypeError(
            "response must be a string."
        )

    response = response.strip()

    if not response:

        raise ValueError(
            "response cannot be empty."
        )

    # Increase turn number.
    state["conversation"]["turn_count"] += 1

    # Store the response.
    state["conversation"]["recent_responses"].append({
        "turn": state["conversation"]["turn_count"],
        "text": response,
    })

    return state

# It keeps the person's own phrase for what they're discussing,
# never an inferred label, so retrieval and question generation stay on their actual subject 
# and the questions sound like a conversation, not a questionnaire.

def update_conversation_topic(
    state: Dict[str, Any],
    extracted_evidence: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Save the latest topic identified by the extractor.

    current_topic:   the user's own phrase (content/trigger/context).
    current_concern: the construct that phrase belongs to.

    Neither is a diagnosis or an inferred personality trait.
    """

    if not isinstance(extracted_evidence, dict):
        return state

    for construct, attributes in extracted_evidence.items():

        if construct not in CONSTRUCTS:
            continue

        if not isinstance(attributes, dict):
            continue

        for attribute in TOPIC_ATTRIBUTES:

            topic = attributes.get(attribute)

            if isinstance(topic, str) and topic.strip():
                state["conversation"]["current_topic"] = topic.strip()
                state["conversation"]["current_concern"] = construct
                return state

    return state


# ============================================================
# 14. UPDATE EXISTING ML MODEL OUTPUT
# ============================================================

# The ML prediction is stored in its own section of the state and only updated through this function,
# which validates the values. Behavioural evidence and the model's prediction never mix,
# so the chatbot cannot influence the ML result and the two are reported separately.
def update_model_output(
    state: Dict[str, Any],
    neurotic_probability: Optional[float] = None,
    non_neurotic_probability: Optional[float] = None,
    confidence: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Store the prediction produced by the existing
    neuroticism ML model.

    Only the values that are passed are updated; values left
    as None keep what is already stored.

    This function does NOT calculate the prediction.
    """

    values = {
        "neurotic_probability": neurotic_probability,
        "non_neurotic_probability": non_neurotic_probability,
        "confidence": confidence,
    }

    provided = {
        name: value
        for name, value in values.items()
        if value is not None
    }

    for name, value in provided.items():

        if not 0 <= value <= 1:

            raise ValueError(
                f"{name} must be between 0 and 1."
            )

    state["model_output"].update(provided)

    return state


# ============================================================
# 15. COPY ASSESSMENT STATE
# ============================================================

def copy_assessment_state(
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Create an independent copy of the assessment state.

    Useful later when testing controller decisions.
    """

    return deepcopy(state)


# ============================================================
# 16. BASIC TEST
# ============================================================
# Run from the project root:
#     python -m rag.assessment.assessment_state

if __name__ == "__main__":

    state = create_assessment_state()

    print("Assessment state created.")
    print("Initial turn count:", state["conversation"]["turn_count"])

    # Turn 1
    add_user_response(
        state,
        "I keep worrying that I might fail my presentation."
    )

    extracted = {
        "worry": {
            "detected": True,
            "temporal_orientation": "future",
            "negative_outcome": "presentation failure",
            "content": "my presentation",
            "frequency": None,          # extractor found nothing
        }
    }

    apply_extracted_evidence(state, extracted, confidence=0.95)
    update_conversation_topic(state, extracted)

    # Turn 2: extractor returns nulls -> must NOT erase evidence
    add_user_response(state, "I don't know.")
    apply_extracted_evidence(
        state,
        {"worry": {"content": None, "temporal_orientation": None}},
    )

    # Turn 3: contradiction -> conflict, value reset for clarification
    add_user_response(state, "Actually it's more about what happened before.")
    apply_extracted_evidence(
        state,
        {"worry": {"temporal_orientation": "past"}},
    )

    print()
    print("Current worry evidence:")
    print(state["constructs"]["worry"])

    print()
    print("Conversation topic:",
          state["conversation"]["current_topic"],
          "| concern:",
          state["conversation"]["current_concern"])

    print()
    print("temporal_orientation state:",
          get_evidence_state(state, "worry", "temporal_orientation"))
    print("content state:",
          get_evidence_state(state, "worry", "content"))
    print("frequency state:",
          get_evidence_state(state, "worry", "frequency"))

    print()
    print("Evidence history:")
    for item in state["evidence_history"]:
        print(item)