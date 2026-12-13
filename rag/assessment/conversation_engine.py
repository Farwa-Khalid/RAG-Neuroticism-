"""
Adaptive Conversation Engine

Used by both the command-line test (rag/tests/test_adaptive_conversation.py)
and the web API (ml_api.py through rag/assessment/chat_service.py).

Responsibilities:
1. Receive the user's concern or answer.
2. Extract evidence relevant to the current assessment objective.
3. Update the existing assessment state.
4. Limit repeated attempts when an answer is unclear.
5. Skip unanswered attributes without treating them as False.
6. Retrieve relevant knowledge and generate the next question.
7. Stop when the user exits or no objectives remain.

Message rules:
- say()  -> notices for the person (kept in conversation["outbox"]).
- ask()  -> questions for the person (kept in conversation["history"]),
            so Gemini and the intent classifier always know what the
            person is answering.

Diagnostic output uses the "rag.assessment.conversation_engine" logger.
The command-line runner shows it; in the web API, set this logger to
INFO to see it.
"""

import logging
import re
from copy import deepcopy

from rag.assessment.assessment_state import (
    CONSTRUCTS,
    create_assessment_state,
    add_user_response,
    apply_extracted_evidence,
    update_conversation_topic,
    update_evidence,
)

from rag.assessment.adaptive_controller import (
    ASSESSMENT_ATTRIBUTES,
    get_next_assessment_objective,
)

from rag.assessment.conversation_rules import (
    normalize_text,
    user_wants_to_stop,
    is_conversation_complaint,
    is_general_worry_denial,
    read_confirmation,
)

from rag.assessment.safety import (
    SUPPORT_MESSAGE,
    detect_risk,
)

from rag.retrieval.semantic_retriever import (
    retrieve_semantic_passages,
)

from rag.retrieval.query_builder import (
    build_user_query,
    retrieve_for_objective,
)

from rag.llm.llm_question_generator import (
    generate_follow_up_question,
    generate_open_question,
)

from rag.llm.llm_evidence_extractor import (
    extract_semantic_evidence,
)

from rag.llm.llm_intent_classifier import (
    classify_user_intent,
)

logger = logging.getLogger(__name__)


# ============================================================
# Constants
# ============================================================

OPENING_QUESTION = (
    "How have you been feeling or responding to situations "
    "in your everyday life recently?"
)

CONFIRMATION_QUESTION = (
    "Would you like to continue the assessment, "
    "or would you prefer to stop here?"
)

APOLOGY = (
    "I'm sorry. I may have misunderstood you "
    "or repeated a question."
)

# Maximum number of unclear answers allowed per objective.
MAX_UNCLEAR_ATTEMPTS = 2

# Maximum clarification questions per objective (or for the opening).
MAX_CLARIFICATIONS = 2

# Consecutive turns the analysis service may fail before ending.
MAX_SERVICE_FAILURES = 3

RESUME_QUESTION = (
    "Has anything lately felt difficult or stressful, "
    "or stayed on your mind?"
)

# Turns in a row without usable evidence before the person is asked
# whether they want to keep talking. The chatbot keeps the conversation
# going with open questions until then.
MAX_OPEN_TURNS = 3

OPEN_CHECK_IN = (
    "We haven't come across anything specific to explore yet. "
    "Would you like to keep talking, or would you prefer to stop here?"
)

OPEN_FOLLOWUP_QUESTION = (
    "Is there anything else that has been on your mind "
    "or affected you recently?"
)

# Used only when Gemini cannot write a question (e.g. a network error).
FALLBACK_OPEN_QUESTION = (
    "Could you tell me a little more about what has been "
    "on your mind lately?"
)

SERVICE_RETRY_NOTICE = (
    "I couldn't analyse that just now because of a technical problem. "
    "Please send your answer again, or type 'exit' to stop."
)

QUESTION_FAILURE_NOTICE = (
    "I had a technical problem preparing my next question."
)

# Conversation fields the engine and chat_service rely on.
# chat_service.py imports these, so they are defined once.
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
# Conversation helpers
# ============================================================

# makes sure every field the chatbot needs exists in state["conversation"]
def ensure_conversation_fields(state):
    """Add any missing conversation fields with their defaults."""

    conversation = state["conversation"]

    for key, default in CONVERSATION_DEFAULTS.items():
        conversation.setdefault(key, deepcopy(default))

    conversation.setdefault("history", [])
    conversation.setdefault("outbox", [])

    return conversation

# Queues a notice (not a question) in the outbox for the API to send
def say(conversation, text):
    """
    A notice for the person (not a question, not a log line).

    It is kept in conversation["outbox"] so that a web API can send it.
    """

    logger.info("\n%s", text)
    conversation.setdefault("outbox", []).append(text)

# Records a question in the history, with the objective it targets, so the next reply has context
def ask(conversation, question, objective=None):
    """
    A question for the person.

    It is kept in conversation["history"], so the next turn's intent
    check, evidence extraction and question writing all know what the
    person is answering.
    """

    logger.info("\nQUESTION:\n%s", question)
    conversation.setdefault("history", []).append(
        assistant_turn(question, objective)
    )

# Builds one bot history entry: role, text, and construct/attribute if any
def assistant_turn(question, objective=None):
    """A history entry that remembers which objective was asked about."""

    turn = {"role": "Assistant", "text": question}

    if objective:
        turn["construct"] = objective["construct"]
        turn["attribute"] = objective["attribute"]

    return turn

# The latest bot question, or the opening question
def last_assistant_question(history):
    """The most recent question shown to the user."""

    for message in reversed(history):

        if message.get("role") == "Assistant" and message.get("text"):
            return message["text"]

    return OPENING_QUESTION

# True when a value is real evidence
def _has_value(value):
    """
    True when a value carries evidence.

    None, "" and [] mean nothing was found. False and 0 are evidence.
    """

    if value is None:
        return False

    if isinstance(value, str) and not value.strip():
        return False

    if isinstance(value, (list, dict, tuple, set)) and len(value) == 0:
        return False

    return True

# Keeps the chat going when there's no objective: Gemini writes an open question
def ask_open_question(state, user_response):
    """
    Keep the conversation going when no objective can be asked about.

    Gemini writes one open question from the conversation. Passages are
    optional background: a failed or empty search changes nothing.
    If Gemini fails, a fixed open question is asked instead.
    """

    conversation = state["conversation"]
    history = conversation.setdefault("history", [])

    passages = get_passages(
        None,
        build_user_query(user_response, conversation.get("current_topic")),
    )

    try:
        question = generate_open_question(
            passages=passages,
            latest_response=user_response,
            conversation_history=history,
            current_topic=(
                conversation.get("current_topic")
                or conversation.get("current_concern")
            ),
            tone=conversation.get("last_valence"),
        )

    except Exception:
        logger.exception("Open question generation failed.")
        question = None

    if not question:
        question = FALLBACK_OPEN_QUESTION

    ask(conversation, question)
    conversation["last_objective"] = None

    return question


def handle_risk(conversation):
    """Show support information and pause. Nothing is analysed or scored."""

    say(conversation, SUPPORT_MESSAGE)

    conversation["last_objective"] = None
    conversation["awaiting_continue_confirmation"] = False
    conversation["termination_reason"] = "safety_pause"

# Stops asking about an objective without recording any value
def skip_objective(conversation, objective_key):
    """Skip an objective without recording any evidence value."""

    skipped = conversation.setdefault("skipped_objectives", [])

    if objective_key not in skipped:
        skipped.append(objective_key)


def completion_reason(state):
    """Say whether any construct was actually explored."""

    explored = any(
        state["constructs"][construct].get("detected") is True
        or any(
            state["constructs"][construct].get(attribute) is not None
            for attribute in attributes
        )
        for construct, attributes in ASSESSMENT_ATTRIBUTES.items()
    )

    return "completed" if explored else "no_construct_detected"

#Asks Gemini for the intent label; returns None on error instead of crashing
def get_user_intent(user_response, last_question):
    """Meaning-based intent label, or None when it cannot be checked."""

    try:
        result = classify_user_intent(user_response, last_question)

    except Exception:
        logger.exception("Intent check encountered an error.")
        return None

    return result.get("intent")

# Only the confirmed values, so the extractor and question generator don't re-ask them
def known_evidence(state):
    """Only the confirmed values, for the extractor."""

    return {
        construct: {
            attribute: value
            for attribute, value in attributes.items()
            if value is not None
        }
        for construct, attributes in state["constructs"].items()
        if any(value is not None for value in attributes.values())
    }


def get_passages(objective_text, user_text):
    """Search with the objective and the user's words. Failure is not fatal."""

    try:
        return retrieve_for_objective(
            retrieve_semantic_passages,
            objective_text,
            user_text,
            top_k=3,
        )

    except Exception:
        logger.exception("Knowledge retrieval failed.")
        return []

# Calls Gemini extraction with the last 6 history lines, the current objective, known evidence and passages
def get_semantic_evidence(
    user_response,
    conversation_history=None,
    objective=None,
    state=None,
):
    """
    Interpret the user's reply using Gemini.

    This function does not update assessment state.
    It returns the semantic extractor's result for later processing.
    """

    # Build context from previous conversation turns.
    previous_history = conversation_history or []

    # Exclude the current response because it is passed separately.
    if (
        previous_history
        and previous_history[-1].get("role") == "User"
        and previous_history[-1].get("text") == user_response
    ):
        previous_history = previous_history[:-1]

    context_lines = []

    for message in previous_history[-6:]:

        role = message.get("role", "Unknown")
        text = message.get("text", "")

        if text:
            context_lines.append(f"{role}: {text}")

    conversation_context = (
        "\n".join(context_lines)
        if context_lines
        else "No previous conversation."
    )

    try:

        return extract_semantic_evidence(
            user_response=user_response,
            conversation_context=conversation_context,
            objective=objective,
            known_evidence=known_evidence(state) if state else None,
            passages=get_passages(
                objective.get("objective") if objective else None,
                user_response,
            ),
        )

    except Exception as exc:

        logger.exception("Semantic evidence extraction encountered an error.")

        return {
            "status": "unavailable",
            "original_response": user_response,
            "evidence": [],
            "clarification_question": None,
            "error": str(exc),
        }


# ============================================================
# Main turn processing
# ============================================================

def process_user_response(state, user_response):
    """
    Process one user response and generate the next question.

    Returns:
        - Objective dictionary when a follow-up question was asked.
        - {"status": ...} dictionary for every other way the
          conversation continues (confirmation, clarification,
          open question, service problem).
        - None when the assessment stops or completes; the reason
          is in conversation["termination_reason"].
    """

    logger.info("\n%s\nUSER RESPONSE\n%s\n%s", "=" * 60, "=" * 60, user_response)

    conversation = ensure_conversation_fields(state)

    # --------------------------------------------------------
    # 1. Save user response
    # --------------------------------------------------------

    add_user_response(state, user_response)

    history = conversation["history"]

    if not history:
        history.append(assistant_turn(OPENING_QUESTION))

    history.append({
        "role": "User",
        "text": user_response,
    })

    # --------------------------------------------------------
    # 1A. Serious distress comes before every other rule
    # --------------------------------------------------------

    if detect_risk(user_response):

        handle_risk(conversation)
        return None

    normalized_response = normalize_text(user_response)

    # True when the last question was the open follow-up.
    was_awaiting_open = conversation.pop("awaiting_open_followup", False)

    # A plain "no" to the open follow-up ends the session.
    if was_awaiting_open and re.fullmatch(
        r"(?:no|nope|nothing|nothing else|no nothing(?: else)?|"
        r"no thanks|no thank you|not really|that's all|thats all)",
        normalized_response,
    ):

        conversation["last_objective"] = None
        conversation["termination_reason"] = completion_reason(state)
        return None

    confirmed_continue = False

    # True when the reply only says "continue".
    confirmation_only = False

    # --------------------------------------------------------
    # 2. Handle pending continue/stop confirmation
    # --------------------------------------------------------

    if conversation.get("awaiting_continue_confirmation", False):

        reply = read_confirmation(user_response)

        if reply == "unclear":

            intent = get_user_intent(
                user_response, CONFIRMATION_QUESTION
            )

            if intent == "distress":

                handle_risk(conversation)
                return None

            if intent == "wants_to_stop":
                reply = "stop"

            elif intent == "wants_to_continue":
                reply = "continue_with_details"

        if reply in {"continue", "continue_with_details"}:

            conversation["awaiting_continue_confirmation"] = False
            conversation["last_objective"] = None

            confirmed_continue = True
            confirmation_only = reply == "continue"

            say(conversation, "Thank you. We can continue the assessment.")

        elif reply == "stop":

            conversation["awaiting_continue_confirmation"] = False
            conversation["exit_requested"] = True
            conversation["termination_reason"] = "user_exit"
            conversation["last_objective"] = None

            say(conversation, "Thank you for your time. Goodbye!")

            return None

        else:

            say(
                conversation,
                "I received your response, but before I continue I need "
                "to check one thing.",
            )
            ask(conversation, CONFIRMATION_QUESTION)

            return {"status": "awaiting_confirmation"}

    # --------------------------------------------------------
    # 3. Handle explicit exit requests
    # --------------------------------------------------------

    if user_wants_to_stop(user_response):

        say(conversation, "Assessment ended at your request.")

        conversation["last_objective"] = None
        conversation["exit_requested"] = True
        conversation["termination_reason"] = "user_exit"

        return None

    previous_objective = conversation.get("last_objective")
    current_turn = conversation["turn_count"]

    objective_attempts = conversation.setdefault(
        "objective_attempts", {}
    )

    # --------------------------------------------------------
    # 4. Detect complaints
    # --------------------------------------------------------

    complaint_detected = False

    # Frustration that also contains information to analyse.
    complaint_with_details = False

    # True when Gemini reads the reply as "nothing is bothering me".
    no_concerns_by_meaning = False

    # True when the objection is to being asked again about something
    # already answered (listed phrase or a "complaint" label).
    objects_to_repeat = False

    if not confirmed_continue:

        # Listed phrases are matched without an API call.
        complaint_detected = is_conversation_complaint(
            user_response
        )

        objects_to_repeat = complaint_detected

        if not complaint_detected:

            intent = get_user_intent(
                user_response,
                last_assistant_question(history[:-1]),
            )

            if intent == "distress":

                handle_risk(conversation)
                return None

            # Wording the rules do not list, such as "there is nothing
            # bothering me", is read by meaning. It only records a
            # denial; it never invents behavioural evidence.
            no_concerns_by_meaning = intent == "no_concerns"

            objects_to_repeat = intent == "complaint"

            # A model's reading never ends the session by itself:
            # the user is asked first.
            complaint_detected = intent == "wants_to_stop"

            # A frustrated reply may still contain information, even
            # when the label misses it, so it is read before pausing.
            complaint_with_details = intent in {
                "complaint", "complaint_with_answer"
            }

    # "I told you already" to the open follow-up, when the person has
    # already said nothing worries them: end cleanly, no apology.
    worry_already_denied = (
        state["constructs"]["worry"].get("detected") is False
    )

    if was_awaiting_open and objects_to_repeat and worry_already_denied:

        conversation["last_objective"] = None
        conversation["termination_reason"] = completion_reason(state)
        return None

    if complaint_detected or complaint_with_details:

        say(conversation, APOLOGY)

    # --------------------------------------------------------
    # 5. Detect a general worry denial
    # --------------------------------------------------------

    explicit_worry_denial = (
        not confirmation_only
        and (
            is_general_worry_denial(user_response)
            or no_concerns_by_meaning
        )
    )

    # "Nothing to add" after the open follow-up ends the session,
    # whatever the wording.
    if (
        was_awaiting_open
        and no_concerns_by_meaning
        and not complaint_detected
    ):

        conversation["last_objective"] = None
        conversation["termination_reason"] = completion_reason(state)
        return None

    current_construct = (
        previous_objective.get("construct")
        if previous_objective
        else None
    )

    # --------------------------------------------------------
    # 6. Extract evidence or handle special responses
    # --------------------------------------------------------

    # Default values for response paths that do not call Gemini.
    semantic_result = None
    rule_based_evidence = {}
    semantic_known_evidence = {}
    semantic_uncertain_evidence = []

    if confirmation_only:

        # A plain confirmation is not behavioural evidence.
        pass

    elif complaint_detected:

        if previous_objective:

            objective_key = (
                f"{previous_objective['construct']}."
                f"{previous_objective['attribute']}"
            )

            objective_attempts[objective_key] = MAX_UNCLEAR_ATTEMPTS
            skip_objective(conversation, objective_key)

            logger.info(
                "\nSkipping '%s' because the user expressed frustration.",
                objective_key,
            )

        conversation["last_objective"] = None
        conversation["awaiting_continue_confirmation"] = True

    else:

        # Keyword rules no longer decide what a reply means. The only
        # rule-recorded value is an explicit general worry denial.
        if explicit_worry_denial and current_construct in {None, "worry"}:

            rule_based_evidence = {"worry": {"detected": False}}

        semantic_result = get_semantic_evidence(
            user_response,
            history,
            objective=previous_objective,
            state=state,
        )

        logger.info(
            "\nSEMANTIC EXTRACTION STATUS: %s"
            "\nREPLY TONE: %s"
            "\nSEMANTIC EVIDENCE: %s",
            semantic_result.get("status"),
            semantic_result.get("valence", "not assessed"),
            semantic_result.get("evidence", []),
        )

        conversation["last_valence"] = semantic_result.get("valence")

        conversation.setdefault("valence_history", []).append({
            "turn": current_turn,
            "valence": semantic_result.get("valence"),
        })

        # Separate semantic evidence by confidence state.
        if semantic_result.get("status") == "ok":

            for item in semantic_result.get("evidence", []):

                item_construct = item.get("construct")
                item_attribute = item.get("attribute")
                evidence_state = item.get("evidence_state")

                # Ignore anything outside the assessment schema.
                if item_attribute not in CONSTRUCTS.get(item_construct, []):
                    continue

                # Rule-based evidence for the same attribute wins.
                if item_attribute in rule_based_evidence.get(
                    item_construct, {}
                ):
                    continue

                if evidence_state == "known":

                    # "Known" with no value is not an answer. Counting
                    # it as one would reset the attempt counter and
                    # repeat the same question indefinitely.
                    if not _has_value(item.get("value")):
                        continue

                    semantic_known_evidence.setdefault(
                        item_construct, {}
                    )[item_attribute] = item.get("value")

                elif evidence_state == "uncertain":

                    semantic_uncertain_evidence.append(item)

        # A failed analysis service is not an unclear answer.
        service_failed = semantic_result.get("status") in {
            "unavailable", "invalid_response"
        }

        if (
            service_failed
            and not rule_based_evidence
            and not complaint_with_details
        ):

            failures = conversation.get("service_failures", 0) + 1
            conversation["service_failures"] = failures

            if failures >= MAX_SERVICE_FAILURES:

                say(
                    conversation,
                    "The analysis service is still unavailable, so we "
                    "will stop here. Your answers were not judged as "
                    "unclear.",
                )

                conversation["last_objective"] = None
                conversation["termination_reason"] = "service_unavailable"
                return None

            # Explain, then ask the same question again so the
            # history shows what the person is answering.
            say(conversation, SERVICE_RETRY_NOTICE)
            ask(
                conversation,
                last_assistant_question(history[:-1]),
                previous_objective,
            )

            return {"status": "service_unavailable"}

        conversation["service_failures"] = 0

        # Apply the two-attempt rule to a current objective.
        if previous_objective:

            construct = previous_objective["construct"]
            attribute = previous_objective["attribute"]

            objective_key = f"{construct}.{attribute}"

            has_valid_evidence = (
                attribute in rule_based_evidence.get(construct, {})
                or attribute in semantic_known_evidence.get(construct, {})
                or (explicit_worry_denial and construct == "worry")
            )

            has_uncertain_evidence = any(
                item.get("construct") == construct
                and item.get("attribute") == attribute
                for item in semantic_uncertain_evidence
            )

            if has_valid_evidence:

                objective_attempts[objective_key] = 0

            elif complaint_with_details:

                # The user objects to this question: do not repeat it.
                skip_objective(conversation, objective_key)

            elif service_failed:

                # The answer could not be analysed: do not count it.
                pass

            elif has_uncertain_evidence:

                # Uncertain evidence is not an unsuccessful attempt,
                # but clarification is still limited.
                clarified = conversation.setdefault(
                    "clarification_attempts", {}
                ).get(objective_key, 0)

                if clarified >= MAX_CLARIFICATIONS:

                    skip_objective(conversation, objective_key)

                    logger.info(
                        "\n'%s' remains uncertain. Moving on without "
                        "treating it as known.",
                        objective_key,
                    )

                else:

                    logger.info(
                        "\nThe response contains potentially relevant "
                        "evidence that needs clarification."
                    )

            else:

                attempts = objective_attempts.get(objective_key, 0) + 1
                objective_attempts[objective_key] = attempts

                if attempts >= MAX_UNCLEAR_ATTEMPTS:

                    skip_objective(conversation, objective_key)

                    logger.info(
                        "\nThe objective '%s' could not be established "
                        "after %s unsuccessful attempts. Skipping it "
                        "without recording False.",
                        attribute,
                        attempts,
                    )

                else:

                    logger.info(
                        "\nI couldn't identify a clear answer to the "
                        "current question. I'll try one clarification."
                    )

    # --------------------------------------------------------
    # 7. Update assessment state
    # --------------------------------------------------------

    has_new_evidence = bool(rule_based_evidence or semantic_known_evidence)

    # Rule-based and established semantic evidence together, used for
    # the conversation topic (and shown in the log).
    combined_known_evidence = deepcopy(rule_based_evidence)

    for construct, attributes in semantic_known_evidence.items():
        combined_known_evidence.setdefault(construct, {}).update(attributes)

    logger.info("\nEXTRACTED EVIDENCE: %s", combined_known_evidence)

    update_conversation_topic(state, combined_known_evidence)

    records_before = len(state["evidence_history"])

    # Store rule-based evidence using the existing method.
    if rule_based_evidence:

        apply_extracted_evidence(
            state=state,
            extracted_evidence=rule_based_evidence,
            source_turn=current_turn,
        )

    # Store semantic known evidence without inventing confidence.
    for construct, attributes in semantic_known_evidence.items():

        for attribute, value in attributes.items():

            update_evidence(
                state=state,
                construct=construct,
                attribute=attribute,
                value=value,
                evidence_state="known",
                source_turn=current_turn,
                confidence=None,
            )

    # Store semantic uncertain evidence in history only.
    for item in semantic_uncertain_evidence:

        update_evidence(
            state=state,
            construct=item["construct"],
            attribute=item["attribute"],
            value=item.get("value"),
            evidence_state="uncertain",
            source_turn=current_turn,
            confidence=None,
        )

    conflicts = [
        record
        for record in state["evidence_history"][records_before:]
        if "conflicts_with" in record
    ]

    if not has_new_evidence:
        logger.info("No established evidence was recorded for this response.")

    logger.info("\nUPDATED WORRY STATE: %s", state["constructs"]["worry"])

    # --------------------------------------------------------
    # 7A. Resume from the opening question after confirmation
    # --------------------------------------------------------

    if (
        confirmation_only
        and previous_objective is None
        and not conversation.get("current_concern")
    ):

        conversation["open_turns"] = 0

        ask_open_question(state, None)

        conversation["initial_clarification_attempted"] = False

        return {"status": "awaiting_open_question"}

    # --------------------------------------------------------
    # 7B. Preserve the user's initial concern as context
    # --------------------------------------------------------

    if (
        previous_objective is None
        and not conversation.get("current_concern")
        and not confirmed_continue
        and not complaint_detected
        and has_new_evidence
        and user_response.strip()
    ):

        conversation["current_concern"] = user_response.strip()

    # Keep the information, then ask before continuing.
    if complaint_with_details:

        conversation["last_objective"] = None
        conversation["awaiting_continue_confirmation"] = True

    # --------------------------------------------------------
    # 8. Pause after a complaint
    # --------------------------------------------------------

    if conversation.get("awaiting_continue_confirmation", False):

        ask(conversation, CONFIRMATION_QUESTION)

        return {"status": "awaiting_confirmation"}

    # --------------------------------------------------------
    # 8A. Resolve a contradiction with an earlier answer
    # --------------------------------------------------------

    asked_conflicts = conversation.setdefault("asked_conflicts", [])

    for record in conflicts:

        key = f"{record['construct']}.{record['attribute']}"

        if key in asked_conflicts:
            continue

        asked_conflicts.append(key)

        topic = record["construct"].replace("_", " ")
        detail = record["attribute"].replace("_", " ")

        question = (
            f"I may have understood two different things about {topic} "
            f"({detail}). Could you describe how it usually is for you?"
        )

        ask(conversation, question, record)

        conversation["last_objective"] = {
            "construct": record["construct"],
            "attribute": record["attribute"],
            "objective": f"Clarify {detail} for {topic}.",
        }

        return {"status": "awaiting_conflict_clarification"}

    # --------------------------------------------------------
    # 8B. Ask for clarification when semantic evidence is uncertain
    # --------------------------------------------------------

    semantic_clarification = (
        semantic_result.get("clarification_question")
        if semantic_result
        and semantic_result.get("status") in {"ok", "no_evidence"}
        else None
    )

    if previous_objective:

        clarification_key = (
            f"{previous_objective['construct']}."
            f"{previous_objective['attribute']}"
        )

        # Not needed once the objective is answered or skipped.
        objective_open = (
            objective_attempts.get(clarification_key) != 0
            and clarification_key
            not in conversation.get("skipped_objectives", [])
        )

    else:

        clarification_key = "opening"

        objective_open = bool(
            semantic_uncertain_evidence or not has_new_evidence
        )

    clarification_counts = conversation.setdefault(
        "clarification_attempts", {}
    )

    uncertain_for_objective = bool(
        previous_objective
        and any(
            item.get("construct") == previous_objective["construct"]
            and item.get("attribute") == previous_objective["attribute"]
            for item in semantic_uncertain_evidence
        )
    )

    if (
        semantic_clarification
        and objective_open
        and clarification_counts.get(clarification_key, 0)
        < MAX_CLARIFICATIONS
    ):

        clarification_counts[clarification_key] = (
            clarification_counts.get(clarification_key, 0) + 1
        )

        ask(conversation, semantic_clarification, previous_objective)

        conversation["last_objective"] = previous_objective

        if previous_objective is None:
            conversation["initial_clarification_attempted"] = True

        return {"status": "awaiting_semantic_clarification"}

    # Uncertain answers without a clarification question also count.
    if uncertain_for_objective and objective_open:

        clarification_counts[clarification_key] = (
            clarification_counts.get(clarification_key, 0) + 1
        )

    # --------------------------------------------------------
    # 9. Handle an unclear initial response
    # --------------------------------------------------------

    if has_new_evidence:
        conversation["open_turns"] = 0

    if (
        previous_objective is None
        and not has_new_evidence
        and not confirmed_continue
        and not conversation.get("open_followup_asked")
    ):

        conversation["initial_clarification_attempted"] = True

        open_turns = conversation.get("open_turns", 0) + 1
        conversation["open_turns"] = open_turns

        # Nothing usable several times in a row: ask the person what
        # they want, instead of ending or pressing on.
        if open_turns > MAX_OPEN_TURNS:

            conversation["open_turns"] = 0
            conversation["awaiting_continue_confirmation"] = True
            conversation["last_objective"] = None

            ask(conversation, OPEN_CHECK_IN)

            return {"status": "awaiting_confirmation"}

        ask_open_question(state, user_response)

        return {"status": "awaiting_open_question"}

    # --------------------------------------------------------
    # 10. Select the next objective that can be asked about
    # --------------------------------------------------------

    # Words used only to continue are not part of the search.
    reply_for_search = None if confirmation_only else user_response

    while True:

        objective = get_next_assessment_objective(state)

        logger.info("\nNEXT ASSESSMENT OBJECTIVE: %s", objective)

        if objective is None:
            break

        # ----------------------------------------------------
        # 11. Retrieve relevant RAG passages
        # ----------------------------------------------------

        passages = get_passages(
            objective["objective"],
            build_user_query(
                reply_for_search,
                conversation.get("current_topic"),
            ),
        )

        logger.info(
            "\nRETRIEVED PASSAGES: %s",
            [
                passage.get("passage_id")
                or passage.get("source", "Unknown source")
                for passage in passages
            ],
        )

        # ----------------------------------------------------
        # 12. Generate the follow-up question
        # ----------------------------------------------------

        try:
            question = generate_follow_up_question(
                objective,
                passages,
                current_concern=(
                    conversation.get("current_topic")
                    or conversation.get("current_concern")
                ),
                latest_response=user_response,
                conversation_history=history,
                known_evidence=known_evidence(state).get(
                    objective["construct"]
                ),
            )

        except Exception:

            # A technical failure is not the objective's fault: do not
            # skip it. Keep talking with a fixed open question; the
            # same objective is chosen again next turn.
            logger.exception("Follow-up question generation failed.")

            say(conversation, QUESTION_FAILURE_NOTICE)
            ask(conversation, FALLBACK_OPEN_QUESTION)

            conversation["last_objective"] = None

            return {"status": "question_generation_failed"}

        if question:

            ask(conversation, question, objective)

            conversation["last_objective"] = objective

            return objective

        # Every wording has been used: move to another objective.
        skip_objective(
            conversation,
            f"{objective['construct']}.{objective['attribute']}",
        )

    # Ask one open question before ending, so that other
    # experiences can still be raised.
    if not conversation.get("open_followup_asked"):

        conversation["open_followup_asked"] = True
        conversation["awaiting_open_followup"] = True
        conversation["last_objective"] = None

        ask(conversation, OPEN_FOLLOWUP_QUESTION)

        return {"status": "awaiting_open_followup"}

    say(
        conversation,
        "Thank you for sharing. That covers everything I wanted to "
        "ask about.",
    )

    conversation["last_objective"] = None
    conversation["termination_reason"] = completion_reason(state)

    return None


# ============================================================
# Command-line runner
# ============================================================

def main():
    """Run an interactive adaptive assessment."""

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    state = create_assessment_state()
    conversation = ensure_conversation_fields(state)
    conversation["history"] = [assistant_turn(OPENING_QUESTION)]

    print("=" * 60)
    print("INTERACTIVE ADAPTIVE ASSESSMENT")
    print("Type 'exit' to end the conversation.")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Initial neutral question
    # --------------------------------------------------------

    user_response = input(
        f"\n{OPENING_QUESTION}\n"
        "You can describe anything that has been on your mind "
        "or affected you.\n> "
    ).strip()

    if not user_response:

        print("No response entered. Ending assessment.")

        conversation["termination_reason"] = "no_response"
        result = None

    else:

        # Risk and exit checks happen inside process_user_response.
        result = process_user_response(state, user_response)

    # --------------------------------------------------------
    # 2. Interactive conversation loop
    # --------------------------------------------------------

    while result is not None:

        user_response = input("\nYour answer:\n> ").strip()

        if not user_response:

            print("Please enter a response, or type 'exit' to stop.")
            continue

        result = process_user_response(state, user_response)

    # --------------------------------------------------------
    # 3. Final assessment summary
    # --------------------------------------------------------

    termination_reason = conversation.get("termination_reason")

    # Do not follow a support message with an evidence report.
    if termination_reason == "safety_pause":
        return

    print("\n" + "=" * 60)
    print("FINAL ASSESSMENT SUMMARY")
    print("=" * 60)

    if termination_reason == "completed":

        skipped_objectives = conversation.get("skipped_objectives", [])

        if skipped_objectives:

            print(
                "\nAssessment reached the end of its "
                "available objectives, but some objectives "
                "were skipped and remain unassessed."
            )

            print("\nSkipped objectives:")

            for objective_key in skipped_objectives:
                print(f"  - {objective_key}")

        else:

            print("\nAssessment completed successfully.")

    elif termination_reason == "user_exit":

        print("\nAssessment stopped at your request.")

    elif termination_reason == "service_unavailable":

        print(
            "\nAssessment stopped because the analysis service "
            "was unavailable."
        )

    elif termination_reason == "no_response":

        print("\nAssessment ended because no response was provided.")

    elif termination_reason == "no_construct_detected":

        print(
            "\nNo clear behavioural pattern was identified "
            "during this assessment."
        )

    # Display evidence for every construct.
    print("\nCOLLECTED BEHAVIOURAL EVIDENCE")
    print("-" * 60)

    for construct, attributes in state["constructs"].items():

        collected_attributes = {
            attribute: value
            for attribute, value in attributes.items()
            if value is not None
        }

        if collected_attributes:

            print(f"\n{construct.upper().replace('_', ' ')}:")

            for attribute, value in collected_attributes.items():
                print(f"  {attribute}: {value}")

    print("\nTotal turns:", conversation["turn_count"])
    print("Evidence records:", len(state["evidence_history"]))


if __name__ == "__main__":
    main()