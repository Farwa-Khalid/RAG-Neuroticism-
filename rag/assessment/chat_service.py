"""
Web-facing wrapper around the conversation engine.

ml_api.py calls these two functions. All conversation decisions are made
by rag/assessment/conversation_engine.py:

    Gemini reads every reply (with the conversation history)
    -> the assessment state is updated
    -> the adaptive controller chooses what is still missing
    -> RAG supplies background passages for that objective
    -> Gemini writes the next question

If no evidence or no passages are found, Gemini still asks an open
question. Retrieval supports the conversation and never blocks it.
"""

import logging
from copy import deepcopy

from rag.assessment.assessment_state import create_assessment_state
from rag.assessment.conversation_engine import (
    OPENING_QUESTION,
    assistant_turn,
    process_user_response,
)

logger = logging.getLogger(__name__)

DEFAULT_ACKNOWLEDGEMENT = "Thank you for sharing that."
FALLBACK_QUESTION = "Could you tell me a little more about that?"
EMPTY_MESSAGE_REPLY = "It looks like your message was empty."
ERROR_MESSAGE = (
    "Sorry, something went wrong while processing your answer. "
    "Could you please send it again?"
)
DEFAULT_CLOSING = "Thank you. We have finished the assessment."
FINISHED_MESSAGE = "This assessment has finished. Thank you."

# Read the role label from the engine itself, so this file never
# drifts from it (e.g. "Assistant" vs "assistant").
ASSISTANT_ROLE = assistant_turn(OPENING_QUESTION).get("role", "Assistant")

# Conversation fields this service and the engine rely on.
# Defined in one place and added to any state that lacks them.
CONVERSATION_DEFAULTS = {
    "awaiting_continue_confirmation": False,
    "exit_requested": False,
    "termination_reason": None,
    "initial_clarification_attempted": False,
    "finished": False,
    "closing_message": None,
    "skipped_objectives": [],
}


# ============================================================
# Helpers
# ============================================================

def _ensure_conversation_fields(state):
    """Add any missing conversation fields with their defaults."""

    conversation = state["conversation"]

    for key, default in CONVERSATION_DEFAULTS.items():
        conversation.setdefault(key, deepcopy(default))

    conversation.setdefault("history", [])
    conversation.setdefault("outbox", [])

    return conversation


def _is_assistant_turn(turn):
    return (
        isinstance(turn, dict)
        and turn.get("role") == ASSISTANT_ROLE
        and isinstance(turn.get("text"), str)
        and turn["text"].strip()
    )


def _last_question(conversation):
    """Return the most recent thing the chatbot asked."""

    for turn in reversed(conversation.get("history", [])):
        if _is_assistant_turn(turn):
            return turn["text"]

    return OPENING_QUESTION


def _response(finished=False, safety_pause=False, reason=None,
              message=None, question=None):
    return {
        "finished": finished,
        "safety_pause": safety_pause,
        "reason": reason,
        "message": message,
        "question": question,
    }


# ============================================================
# Public API
# ============================================================

def start_conversation():
    """Return (state, opening_question)."""

    state = create_assessment_state()
    conversation = _ensure_conversation_fields(state)

    conversation["history"] = [assistant_turn(OPENING_QUESTION)]

    return state, OPENING_QUESTION


def handle_message(state, text):
    """
    Process one user message.

    Returns a dict:
        finished     True when the assessment is over
        safety_pause True when it paused because of serious distress
        reason       termination reason, or None
        message      acknowledgement or closing text
        question     the next thing the chatbot asks (None when finished)
    """

    conversation = _ensure_conversation_fields(state)

    # --------------------------------------------------------
    # 1. Already finished
    # --------------------------------------------------------
    if conversation.get("finished"):
        reason = conversation.get("termination_reason")
        safety_pause = reason == "safety_pause"

        # After a safety pause, repeat the engine's own support
        # message instead of a generic ending.
        if safety_pause and conversation.get("closing_message"):
            message = conversation["closing_message"]
        else:
            message = FINISHED_MESSAGE

        return _response(
            finished=True,
            safety_pause=safety_pause,
            reason=reason,
            message=message,
        )

    # --------------------------------------------------------
    # 2. Empty message: do not call the engine
    # --------------------------------------------------------
    if not isinstance(text, str) or not text.strip():
        return _response(
            message=EMPTY_MESSAGE_REPLY,
            question=_last_question(conversation),
        )

    # --------------------------------------------------------
    # 3. Run the engine, rolling back on failure
    # --------------------------------------------------------
    snapshot = deepcopy(state)

    history = conversation["history"]
    seen = len(history)
    conversation["outbox"] = []

    try:
        result = process_user_response(state, text)

    except Exception:
        logger.exception("Conversation engine failed; state rolled back.")

        state.clear()
        state.update(snapshot)

        return _response(
            message=ERROR_MESSAGE,
            question=_last_question(state["conversation"]),
        )

    # Re-read: the engine may have replaced these objects.
    conversation = state["conversation"]

    notices = [
        notice
        for notice in conversation.get("outbox", [])
        if isinstance(notice, str) and notice.strip()
    ]
    questions = [
        turn["text"]
        for turn in conversation.get("history", [])[seen:]
        if _is_assistant_turn(turn)
    ]

    # --------------------------------------------------------
    # 4. The conversation ended
    # --------------------------------------------------------
    if result is None:
        conversation["finished"] = True
        reason = conversation.get("termination_reason")

        closing = " ".join(notices + questions) or DEFAULT_CLOSING
        conversation["closing_message"] = closing

        return _response(
            finished=True,
            safety_pause=reason == "safety_pause",
            reason=reason,
            message=closing,
        )

    # --------------------------------------------------------
    # 5. The conversation continues
    # --------------------------------------------------------

    # No question was generated: ask the fallback question and save
    # it to history, so the engine knows what the user is answering.
    if not questions:
        conversation.setdefault("history", []).append(
            assistant_turn(FALLBACK_QUESTION)
        )
        questions = [FALLBACK_QUESTION]

    message_parts = notices + questions[:-1]

    return _response(
        message=" ".join(message_parts) or DEFAULT_ACKNOWLEDGEMENT,
        question=questions[-1],
    )