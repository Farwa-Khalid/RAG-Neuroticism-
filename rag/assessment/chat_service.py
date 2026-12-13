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

Safety pause:
    When serious distress is detected, the assessment pauses (it does
    not finish). Messages within SAFETY_PAUSE_MINUTES get the support
    message again. After that, the participant is asked whether they
    want to continue or stop. A message showing distress at any point
    shows the support message again and restarts the pause.
"""

import logging
import time
from copy import deepcopy

from rag.assessment.assessment_state import create_assessment_state
from rag.assessment.conversation_engine import (
    OPENING_QUESTION,
    RESUME_QUESTION,
    ask,
    assistant_turn,
    ensure_conversation_fields,
    get_user_intent,
    process_user_response,
)
from rag.assessment.conversation_rules import normalize_text, read_confirmation
from rag.assessment.safety import (
    SAFETY_GOODBYE,
    SAFETY_PAUSE_MINUTES,
    SAFETY_RESUME_MESSAGE,
    SAFETY_RESUME_QUESTION,
    SUPPORT_MESSAGE,
    detect_risk,
)

logger = logging.getLogger(__name__)

DEFAULT_ACKNOWLEDGEMENT = "Thank you for sharing that."
FALLBACK_QUESTION = "Could you tell me a little more about that?"
EMPTY_MESSAGE_REPLY = "It looks like your message was empty."
NO_WORDS_REPLY = (
    "I couldn't find any words in your message. "
    "Could you answer in a few words?"
)
ERROR_MESSAGE = (
    "Sorry, something went wrong while processing your answer. "
    "Could you please send it again?"
)
DEFAULT_CLOSING = "Thank you. We have finished the assessment."
FINISHED_MESSAGE = "This assessment has finished. Thank you."
RESUME_ACKNOWLEDGEMENT = "Thank you. We can continue at your own pace."

# Read the role label from the engine itself, so this file never
# drifts from it (e.g. "Assistant" vs "assistant").
ASSISTANT_ROLE = assistant_turn(OPENING_QUESTION).get("role", "Assistant")

# Conversation fields (CONVERSATION_DEFAULTS) are defined once, in
# conversation_engine.py, and added by ensure_conversation_fields().
# The safety-pause fields below are only used in this file:
#   safety_paused   True while the assessment is paused
#   paused_at       time.time() when the pause started (or restarted)
#   resume_offered  True once "continue or stop?" has been asked


# ============================================================
# Helpers
# ============================================================

# It's a defensive filter that accepts only well-formed, non-empty chatbot messages from the history,
# so the system can reliably find the last question asked without crashing on bad data.
def _is_assistant_turn(turn):
    return bool(
        isinstance(turn, dict)
        and turn.get("role") == ASSISTANT_ROLE
        and isinstance(turn.get("text"), str)
        and turn["text"].strip()
    )

# It gives the extractor the most recent chatbot message, falling back to the opening question,
# so short answers like 'every day' are understood in context and linked to the right evidence attribute.
def _last_question(conversation):
    """Return the most recent thing the chatbot asked."""

    for turn in reversed(conversation.get("history") or []):
        if _is_assistant_turn(turn):
            return turn["text"]

    return OPENING_QUESTION

# It's a single response builder that gives every chatbot reply the same structure
# (status flags, reason, display message and next question),
# so the API and frontend can handle every turn the same way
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
# Safety pause
# ============================================================

# When risk is detected, it pauses the assessment,
# drops any pending question so later replies aren't misread as evidence,
# shows a support message, and keeps the session open so the person can safely resume after a short window
def _start_safety_pause(conversation, now, message=SUPPORT_MESSAGE):
    """Pause (or restart the pause) and show the support message."""

    conversation["safety_paused"] = True
    conversation["paused_at"] = now
    conversation["resume_offered"] = False
    conversation["termination_reason"] = "safety_pause"
    conversation["last_objective"] = None
    conversation["awaiting_continue_confirmation"] = False
    conversation["closing_message"] = message

    # The input stays open (finished=False) so the person can come
    # back later; the frontend shows the support message.
    return _response(
        finished=False,
        safety_pause=True,
        reason="safety_pause",
        message=message,
    )

#After the person chooses to continue, it clears every pause field, resets the open-turn budget,
# and restarts with a gentle open question.
# The evidence collected before the pause is kept,
# and the controller picks the next objective from it on the following turn

def _resume_assessment(conversation):
    """Leave the pause and continue with an open question."""

    conversation["safety_paused"] = False
    conversation["paused_at"] = None
    conversation["resume_offered"] = False
    conversation["termination_reason"] = None
    conversation["closing_message"] = None
    conversation["last_objective"] = None
    conversation["awaiting_continue_confirmation"] = False
    conversation["open_turns"] = 0

    ask(conversation, RESUME_QUESTION)

    return _response(
        message=RESUME_ACKNOWLEDGEMENT,
        question=RESUME_QUESTION,
    )


def _stop_after_pause(conversation):
    """End the assessment at the person's request, after a pause."""

    conversation["safety_paused"] = False
    conversation["paused_at"] = None
    conversation["resume_offered"] = False
    conversation["finished"] = True
    conversation["exit_requested"] = True
    conversation["termination_reason"] = "user_exit"
    conversation["closing_message"] = SAFETY_GOODBYE

    return _response(
        finished=True,
        reason="user_exit",
        message=SAFETY_GOODBYE,
    )

# While paused, messages are never used as evidence. 
# Each one is first checked for distress, then for an answer to the continue-or-stop question 
# (rules first, an LLM fallback for unclear replies),
# and only after the time window has passed is the person offered the choice to resume.

def _handle_paused_message(conversation, text, now):
    """
    Handle a message that arrives while the assessment is paused.

    The message is NOT analysed or stored as evidence.
    """

    has_text = isinstance(text, str) and bool(text.strip())

    # Distress again: show support and restart the pause.
    if has_text and detect_risk(text):
        return _start_safety_pause(conversation, now)

    # "Continue or stop?" was asked: read the answer.
    if conversation.get("resume_offered") and has_text:

        reply = read_confirmation(text)

        if reply == "unclear":

            intent = get_user_intent(text, SAFETY_RESUME_QUESTION)

            if intent == "distress":
                return _start_safety_pause(conversation, now)

            if intent == "wants_to_stop":
                reply = "stop"

            elif intent == "wants_to_continue":
                reply = "continue"

        if reply in {"continue", "continue_with_details"}:
            return _resume_assessment(conversation)

        if reply == "stop":
            return _stop_after_pause(conversation)

        # Still unclear: ask again.
        return _response(
            safety_pause=True,
            reason="safety_pause",
            question=SAFETY_RESUME_QUESTION,
        )

    paused_at = conversation.get("paused_at")

    if paused_at is None:
        # Save it, otherwise the window restarts on every message
        # and the pause never ends.
        paused_at = now
        conversation["paused_at"] = now

    pause_over = now - paused_at >= SAFETY_PAUSE_MINUTES * 60

    # Pause is over: check in, then ask whether to continue.
    if pause_over:

        conversation["resume_offered"] = True
        ask(conversation, SAFETY_RESUME_QUESTION)

        return _response(
            safety_pause=True,
            reason="safety_pause",
            message=SAFETY_RESUME_MESSAGE,
            question=SAFETY_RESUME_QUESTION,
        )

    # Still within the pause: show the support message again.
    return _response(
        safety_pause=True,
        reason="safety_pause",
        message=conversation.get("closing_message") or SUPPORT_MESSAGE,
    )


# ============================================================
# Public API
# ============================================================

def start_conversation():
    """Return (state, opening_question)."""

    state = create_assessment_state()
    conversation = ensure_conversation_fields(state)

    conversation["history"] = [assistant_turn(OPENING_QUESTION)]

    return state, OPENING_QUESTION


def handle_message(state, text, now=None):
    """
    Process one user message.

    Args:
        state: the assessment state.
        text:  the user's message.
        now:   current time in seconds (time.time()). Only needed for
               tests; leave it out in ml_api.py.

    Returns a dict:
        finished     True when the assessment is over (disable input)
        safety_pause True while paused because of serious distress
                     (keep input enabled; show the message prominently)
        reason       termination reason, or None
        message      acknowledgement, support or closing text
        question     the next thing the chatbot asks, or None
    """

    if now is None:
        now = time.time()

    conversation = ensure_conversation_fields(state)

    # --------------------------------------------------------
    # 1. Paused for safety
    # --------------------------------------------------------
    if conversation.get("safety_paused"):
        return _handle_paused_message(conversation, text, now)

    # --------------------------------------------------------
    # 2. Already finished
    # --------------------------------------------------------
    if conversation.get("finished"):
        return _response(
            finished=True,
            reason=conversation.get("termination_reason"),
            message=conversation.get("closing_message") or FINISHED_MESSAGE,
        )

    # --------------------------------------------------------
    # 3. Empty message: do not call the engine
    # --------------------------------------------------------
    if not isinstance(text, str) or not text.strip():
        return _response(
            message=EMPTY_MESSAGE_REPLY,
            question=_last_question(conversation),
        )

    # Punctuation or symbols alone (";", "...") carry nothing to analyse:
    # do not call Gemini, count a turn or store it as an answer.
    # normalize_text() keeps letters of every script and numbers.
    if not normalize_text(text):
        return _response(
            message=NO_WORDS_REPLY,
            question=_last_question(conversation),
        )

    # --------------------------------------------------------
    # 4. Run the engine, rolling back on failure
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
        for turn in (conversation.get("history") or [])[seen:]
        if _is_assistant_turn(turn)
    ]

    # --------------------------------------------------------
    # 5. The conversation ended or paused
    # --------------------------------------------------------
    if result is None:

        reason = conversation.get("termination_reason")

        # Serious distress: pause instead of finishing.
        if reason == "safety_pause":
            message = " ".join(notices) or SUPPORT_MESSAGE
            return _start_safety_pause(conversation, now, message)

        conversation["finished"] = True

        closing = " ".join(notices + questions) or DEFAULT_CLOSING
        conversation["closing_message"] = closing

        return _response(
            finished=True,
            reason=reason,
            message=closing,
        )

    # --------------------------------------------------------
    # 6. The conversation continues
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