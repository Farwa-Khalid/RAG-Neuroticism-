"""
Offline tests for ml_api.py's chatbot routes.

Run from the project root:   python rag/tests/test_api.py

Needs Flask (already in your project). The ML models, Gemini and retrieval
are replaced with stand-ins, so nothing is loaded or called. The real
conversation engine, controller and API code run.
"""

import os
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

SEMANTIC = {"status": "no_evidence", "evidence": [],
            "clarification_question": None, "valence": "neutral"}
SCORED = []
RETRIEVAL = {"fail": False}


def stub(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


def extract(**kwargs):
    reply = kwargs["user_response"].lower()
    result = dict(SEMANTIC)

    if "worry" in reply and "stop worrying" not in reply:
        result.update(status="ok", valence="negative", evidence=[
            {"construct": "worry", "attribute": "detected", "value": True,
             "evidence_state": "known", "evidence_text": "worry"}])

    return result


def retrieve(query, top_k=3):
    if RETRIEVAL["fail"]:
        raise RuntimeError("index offline")
    return []


stub("google.genai.types", GenerateContentConfig=lambda **k: None)
stub("google", genai=stub("google.genai", Client=None,
                          types=sys.modules["google.genai.types"]))
stub("dotenv", load_dotenv=lambda *a, **k: None)
stub("rag.llm.llm_evidence_extractor", extract_semantic_evidence=extract)
stub("rag.llm.llm_intent_classifier",
     classify_user_intent=lambda *a, **k: {"intent": "answer"})
stub("rag.retrieval.semantic_retriever", retrieve_semantic_passages=retrieve)
os.environ.pop("GEMINI_API_KEY", None)

stub("emotion_module")
stub("emotion_module.emotion_model", detect_emotions=lambda t: {})
stub("sentiment_module")
stub("sentiment_module.sentiment_model", detect_sentiment=lambda t: {},
     explain_sentiment=lambda t: {})
stub("toxicity_module")
stub("toxicity_module.toxicity_model", detect_toxicity=lambda t: {})
stub("neuroticism_module")


def fake_predict(text):
    SCORED.append(text)
    return {"neurotic_probability": 60.0, "non_neurotic_probability": 40.0,
            "confidence": 80.0}


stub("neuroticism_module.neuroticism_model", predict_neuroticism=fake_predict)
stub("explainability", explain=lambda m, t: {})

import ml_api  # noqa: E402

client = ml_api.app.test_client()
results = []


def check(name, condition):
    results.append(bool(condition))
    if not condition:
        print("FAIL ", name)


def start():
    return client.post("/api/chatbot/start").get_json()


def send(conversation_id, text):
    return client.post("/api/chatbot/message", json={
        "conversation_id": conversation_id, "message": text})


first = start()
check("start returns the opening question",
      first["question"] and first["phase"] == "initial_assessment")

# Evidence -> controller objective -> a follow-up question
cid = first["conversation_id"]
data = send(cid, "I keep having a worry about my presentation.").get_json()
check("evidence leads to a follow-up question",
      data["phase"] == "initial_assessment" and data["question"]
      and data["question"].endswith("?"))
state = ml_api.rag_conversation_states[cid]
check("assistant questions are kept in the history",
      any(t["role"] == "Assistant" and t["text"] == data["question"]
          for t in state["conversation"]["history"]))
check("the ML model scored a full reply", len(SCORED) == 1)

# The old substring rules ended the chat on "stop" and "end"
for text in ["I want to stop worrying about it.",
             "My friend and I spent the weekend together.",
             "I tend to overthink at the end of the day."]:
    cid = start()["conversation_id"]
    data = send(cid, text).get_json()
    check(f"does not end: {text}", data["phase"] == "initial_assessment")

# No evidence: the conversation continues with an open question
cid = start()["conversation_id"]
for turn in range(3):
    data = send(cid, "Things are fine, nothing special.").get_json()
    check(f"empty reply {turn + 1} is followed by a question",
          data["phase"] == "initial_assessment"
          and data["question"] and data["question"].endswith("?"))

data = send(cid, "Still nothing much to say.").get_json()
check("after repeated empty replies the person is asked to continue or stop",
      data["phase"] == "initial_assessment"
      and "keep talking" in data["question"])
data = send(cid, "yes").get_json()
check("choosing to continue brings a new question",
      data["phase"] == "initial_assessment" and data["question"].endswith("?"))
data = send(cid, "I'd like to stop now.").get_json()
check("a clear stop ends the assessment with results",
      data["phase"] == "assessment_complete" and data["result"] is not None
      and data["safety_pause"] is False)
data = send(cid, "hello again").get_json()
check("messages after the end do not restart it",
      data["phase"] == "assessment_complete")

# Retrieval failure never blocks the conversation
RETRIEVAL["fail"] = True
cid = start()["conversation_id"]
data = send(cid, "I keep having a worry about exams.").get_json()
check("retrieval failure still gives a question",
      data["phase"] == "initial_assessment" and data["question"])
RETRIEVAL["fail"] = False

# Distress
SCORED.clear()
cid = start()["conversation_id"]
data = send(cid, "I want to die").get_json()
check("distress pauses with support information and no score",
      data["phase"] == "assessment_complete" and data["safety_pause"] is True
      and data["result"] is None and "1122" in data["message"])
check("distress text is not sent to the ML model", not SCORED)

# Input checks
check("unknown conversation is 404",
      send("nope", "hello there friend").status_code == 404)
cid = start()["conversation_id"]
check("empty message is 400", send(cid, "   ").status_code == 400)

# Short replies are not scored
SCORED.clear()
cid = start()["conversation_id"]
send(cid, "I keep having a worry about my exams.")
send(cid, "daily")
check("only replies of 4+ words are scored", len(SCORED) == 1)

print(f"\n{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
