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

from rag.assessment.assessment_state import create_assessment_state
from rag.assessment.conversation_engine import (
    OPENING_QUESTION,
    assistant_turn,
    process_user_response,
)

DEFAULT_ACKNOWLEDGEMENT = "Thank you for sharing that."


def start_conversation():
    """Return (state, opening_question)."""

    state = create_assessment_state()
    conversation = state["conversation"]

    conversation["awaiting_continue_confirmation"] = False
    conversation["exit_requested"] = False
    conversation["termination_reason"] = None
    conversation["initial_clarification_attempted"] = False
    conversation["finished"] = False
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

    conversation = state["conversation"]

    if conversation.get("finished"):
        return {
            "finished": True,
            "safety_pause": conversation.get("termination_reason")
            == "safety_pause",
            "reason": conversation.get("termination_reason"),
            "message": "This assessment has finished. Thank you.",
            "question": None,
        }

    history = conversation.setdefault("history", [])
    seen = len(history)
    conversation["outbox"] = []

    result = process_user_response(state, text)

    notices = list(conversation.get("outbox", []))
    questions = [
        turn["text"]
        for turn in conversation["history"][seen:]
        if turn.get("role") == "Assistant" and turn.get("text")
    ]
    replies = notices + questions

    if result is None:
        conversation["finished"] = True
        reason = conversation.get("termination_reason")

        return {
            "finished": True,
            "safety_pause": reason == "safety_pause",
            "reason": reason,
            "message": " ".join(replies)
            or "Thank you. We have finished the assessment.",
            "question": None,
        }

    if not replies:
        replies = ["Could you tell me a little more about that?"]

    return {
        "finished": False,
        "safety_pause": False,
        "reason": None,
        "message": " ".join(replies[:-1]) or DEFAULT_ACKNOWLEDGEMENT,
        "question": replies[-1],
    }
