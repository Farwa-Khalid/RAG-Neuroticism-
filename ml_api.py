"""
JSON API wrapper for the ML modules.
Runs on port 5000. Called by the main FastAPI backend.
"""

import threading
import uuid

from flask import Flask, request, jsonify
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# RAG CHATBOT
# ==========================================
# All conversation decisions are made by the conversation engine:
# Gemini reads each reply with the conversation history, the adaptive
# controller chooses what is still missing, RAG supplies background
# passages, and Gemini writes the next question. No keyword rules decide
# what a reply means or whether the conversation continues.
from rag.assessment.assessment_state import update_model_output
from rag.assessment.chat_service import start_conversation, handle_message
from rag.retrieval.semantic_retriever import warm_up as warm_up_retrieval

from emotion_module.emotion_model import detect_emotions
from sentiment_module.sentiment_model import detect_sentiment, explain_sentiment
from toxicity_module.toxicity_model import detect_toxicity
from neuroticism_module.neuroticism_model import predict_neuroticism
from explainability import explain as explain_prediction

# ==========================================

app = Flask(__name__)
rag_conversation_states = {}
_conversation_locks = {}

# Load the retrieval model and embed the knowledge base in the
# background, so the first chatbot user does not wait for it. If it
# fails, the chatbot still works without RAG passages.
threading.Thread(
    target=lambda: warm_up_retrieval() or print(
        "Retrieval unavailable - chatbot will run without RAG passages."
    ),
    daemon=True,
).start()

# The ML model is not run on very short replies such as "yes" or "stop".
MIN_WORDS_FOR_ML = 4


def _lock_for(conversation_id):
    return _conversation_locks.setdefault(conversation_id, threading.Lock())


def format_final_result(state):
    final_neurotic = 0
    final_confidence = 0
    if state.get("model_output", {}).get("neurotic_probability") is not None:
        final_neurotic = round(state["model_output"]["neurotic_probability"] * 100)
        if state["model_output"].get("confidence") is not None:
            final_confidence = round(state["model_output"]["confidence"] * 100)

    return {
        "neurotic_score": final_neurotic,
        "confidence": final_confidence,
        "prediction": "Neurotic" if final_neurotic > 50 else "Non-Neurotic"
    }


def score_with_ml_model(state, text):
    """Store the ML prediction. It stays separate from behavioural evidence."""

    if len(text.split()) < MIN_WORDS_FOR_ML:
        return

    try:
        ml_result = predict_neuroticism(text)
        update_model_output(
            state,
            neurotic_probability=ml_result["neurotic_probability"] / 100.0,
            non_neurotic_probability=ml_result["non_neurotic_probability"] / 100.0,
            confidence=ml_result.get("confidence", 0.0) / 100.0
        )
    except Exception as e:
        print(f"ML model scoring failed: {e}")


# ================= TEXT ANALYSIS =================
@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    return jsonify({"neuroticism": predict_neuroticism(text)})

# ================= RAG CHATBOT =================
@app.route("/api/chatbot/start", methods=["POST"])
def api_chatbot_start():
    state, question = start_conversation()
    conversation_id = str(uuid.uuid4())
    rag_conversation_states[conversation_id] = state

    return jsonify({
        "conversation_id": conversation_id,
        "message": "Hi! I'd like to understand how you usually experience different situations. Let's start.",
        "question": question,
        "phase": "initial_assessment",
    })


@app.route("/api/chatbot/message", methods=["POST"])
def api_chatbot_message():
    data = request.get_json(silent=True) or {}
    conversation_id = data.get("conversation_id")
    user_message = (data.get("message") or "").strip()

    state = rag_conversation_states.get(conversation_id)
    if not state:
        return jsonify({"error": "Conversation not found"}), 404

    if not user_message:
        return jsonify({"error": "Missing 'message' field"}), 400

    with _lock_for(conversation_id):
        conversation = state["conversation"]
        was_finished = conversation.get("finished", False)
        was_paused = conversation.get("safety_paused", False)

        outcome = handle_message(state, user_message)

        # Remember that this conversation had a safety pause.
        if outcome["safety_pause"]:
            conversation["safety_pause_occurred"] = True

        # Messages sent while paused, or the reply that ends a pause,
        # are not about the person's everyday experiences: not scored.
        if not was_finished and not was_paused and not outcome["safety_pause"]:
            score_with_ml_model(state, user_message)

        if outcome["finished"]:
            message = outcome["message"]

            if conversation.get("safety_pause_occurred"):
                # No score is shown in a conversation that had a
                # distress message, even if it was resumed later.
                result = None
            else:
                result = format_final_result(state)
                message += " Here are your results based on what we gathered so far."

            return jsonify({
                "conversation_id": conversation_id,
                "phase": "assessment_complete",
                "message": message,
                "question": None,
                "recommendations": [],
                "safety_pause": False,
                "result": result
            })

        # Ongoing conversation, or paused for safety (input stays open).
        return jsonify({
            "conversation_id": conversation_id,
            "phase": "safety_pause" if outcome["safety_pause"] else "initial_assessment",
            "message": outcome["message"],
            "question": outcome["question"],
            "safety_pause": outcome["safety_pause"],
            "result": state
        })


@app.route("/api/chatbot/action", methods=["POST"])
def api_chatbot_action():
    return jsonify({"status": "success", "message": "Action acknowledged in RAG flow."})

# ================= HEALTH =================
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "ml-api"})

# ================= EMOTION =================
@app.route("/api/analyze/emotion", methods=["POST"])
def api_analyze_emotion():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    try:
        result = detect_emotions(text)
        return jsonify({"emotion": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= SENTIMENT =================
@app.route("/api/analyze/sentiment", methods=["POST"])
def api_analyze_sentiment():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    try:
        result = detect_sentiment(text)
        return jsonify({"sentiment": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/explain/sentiment", methods=["POST"])
def api_explain_sentiment():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    try:
        result = explain_sentiment(text) 
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= TOXICITY =================
@app.route("/api/analyze/toxicity", methods=["POST"])
def api_analyze_toxicity():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    try:
        result = detect_toxicity(text)
        return jsonify({"toxicity": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= EXPLAINABILITY ENDPOINT =================
@app.route("/api/explain/<module>", methods=["POST"])
def api_explain(module):
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    
    if module not in ("sentiment", "toxicity", "emotion"):
        return jsonify({"error": f"Explainability not supported for module: {module}"}), 400
        
    try:
        result = explain_prediction(module, text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)