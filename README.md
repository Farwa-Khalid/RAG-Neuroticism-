RAG-Based Adaptive Neuroticism Assessment

An adaptive chatbot that talks with a person and gradually collects behavioural evidence related to neuroticism (for example how often someone worries, how long it lasts and whether they can stop it). It was built as a Final Year Project and is part of the AI Behavioural Analysis Platform.

Research use only. This is not a clinical or diagnostic tool. The chatbot collects behavioural evidence. It never diagnoses anyone and never changes the platform's separate ML neuroticism prediction.

How it works
The person writes a message.
Safety and intent check. Simple rules run first. When they do not match, Gemini reads the meaning of the reply: a wish to stop, frustration, a denial ("I don't worry", "there is nothing bothering me") or signs of serious distress. Distress pauses the assessment with a support message. A denial is stored as worry: false and never creates other evidence.
Evidence extraction. Gemini reads the message together with the conversation and returns structured evidence. Each item has a construct, an attribute, a value, the person's own supporting words and a state: known, unknown or uncertain. Code safeguards then check the result (the quote must really appear in the message, hedges such as "I guess" or "sometimes... sometimes" become uncertain, one normal bad event is not a pattern).
Assessment state. The evidence is stored. "Not mentioned" stays unknown. Unsure answers stay uncertain.
Adaptive controller. It looks at the state and chooses what is still missing.
RAG retrieval. The retriever searches the research knowledge base for passages about that missing item. The passages are background for the question writer. They are never used as proof that the person has a trait.
Question generation. Gemini writes one natural follow-up question. If the question is off target, repeated or Gemini is unavailable, a reviewed fallback question is used.
If nothing relevant is found, the chatbot still continues with a natural open question. After three open questions in a row it asks whether the person wants to continue or stop.

RAG supports the conversation. It never limits the chatbot's ability to talk.

Project structure
text
RAG-Neuroticism/
├── ml_api.py                  Flask API (port 5000); chatbot routes plus the platform's ML routes
├── requirements.txt
├── README.md
│
├── rag/
│   ├── assessment/            Conversation and assessment logic
│   │   ├── chat_service.py          start_conversation() and handle_message(): the API entry points
│   │   ├── conversation_engine.py   Runs one conversation turn end to end
│   │   ├── adaptive_controller.py   Chooses the next objective from what is missing
│   │   ├── assessment_state.py      Stores evidence as known / unknown / uncertain
│   │   ├── conversation_rules.py    Stop, denial and frustration wording rules
│   │   ├── safety.py                Distress detection and the support message
│   │
│   ├── llm/                   Gemini integration
│   │   ├── gemini_retry.py            Retries a Gemini call twice when Gemini is busy (503, 429, timeouts)
│   │   ├── llm_evidence_extractor.py  Reads a reply and returns structured evidence
│   │   ├── llm_intent_classifier.py   Detects stop, frustration, no-concerns and distress by meaning
│   │   └── llm_question_generator.py  Writes questions; reviewed fallbacks; alignment and repetition checks
│   │
│   ├── retrieval/             RAG search
│   │   ├── knowledge_retriever.py   Loads the knowledge files
│   │   ├── passage_retriever.py     Splits files into passages
│   │   ├── passage_filter.py        Leaves chatbot-design text out of the search index
│   │   ├── query_builder.py         Combines the objective and the user's words (objective weight 0.8)
│   │   └── semantic_retriever.py    MPNet embedding search
│   │
│   ├── knowledge_base/        Eight research documents (the primary source of psychological knowledge)
│   ├── behavioral_schema/     Definition of constructs and attributes (reference documents)
│   ├── sources/sources.json   Source list for the knowledge base
│   │
│   ├── evaluation/            Reproducible measurements
│   │   ├── data/                    Reviewed test cases (retrieval and extraction)
│   │   ├── metrics.py               Scoring functions
│   │   ├── run_baseline.py          Runs the measurements
│   │   ├── audits/                  Early audit scripts (evidence of the audit)
│   │   ├── results/                 Timestamped runs; results/history/ holds earlier runs
│   │   └── kb_gap_template.md       Layout for knowledge files still to be written
│   │
│   └── tests/                 Automated checks (see below)
│
├── archive/                   Kept for history, not used at runtime
│   ├── old_tests/                 18 early tests, superseded by the current tests
│   ├── legacy/                    The first keyword evidence extractor and its audit
│   └── one_time_scripts/          Scripts that were run once
│
└── neuroticism_module/        NOT in this repository. See "Embedder".
Setup (Windows PowerShell)
powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

Create a .env file in the project root (never commit it):

text
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
Embedder

Retrieval loads a local MPNet model from:

text
neuroticism_module/mpnet_embedder/mpnet_embedder

The model file is about 438 MB, so it is not stored on GitHub. In the platform's main repository this folder already exists next to rag/. When running this repository on its own, copy the folder to the project root.

Run

Chat in the terminal:

powershell
python -m rag.tests.test_adaptive_conversation

API (needs the platform's emotion, sentiment, toxicity and explainability modules, which live in the main repository):

powershell
python ml_api.py
Route	Purpose
POST /api/chatbot/start	Starts a conversation and returns the opening question
POST /api/chatbot/message	Sends the person's reply; returns the next question, or the final result when finished

A finished reply has phase assessment_complete. If the assessment paused for safety, safety_pause is true and result is null. rag/tests/test_api.py shows the exact response shapes.

Tests

All tests run offline with stand-in modules, so no API key or model is needed. Run from the project root:

Command	What it checks
python rag/tests/test_step1.py	Stop and denial rules, safety, repeated questions, fallbacks
python rag/tests/test_frustration.py	The "continue or stop?" flow
python rag/tests/test_step2.py	Gemini evidence reading, positive and neutral replies
python rag/tests/test_step3.py	Retrieval, weights, question checks, open questions
python rag/tests/test_step4.py	Evaluation scoring functions
python rag/tests/test_bugfix.py	Hedged answers, duplicate evidence, approximate numbers, prompt rules
python rag/tests/test_api.py	API routes
python rag/tests/test_step10.py	"Nothing bothering me" replies read by meaning
python rag/tests/test_step11.py	Gemini retry and the clean ending after "I told you already"
python rag/evaluation/audits/audit_conversation.py	Conversation control audit (21 checks)

Several tests also have a live mode (--live) that calls the real Gemini API. The 18 early tests were reviewed and moved to archive/old_tests/. They are kept as history only.

Evaluation

rag/evaluation/run_baseline.py measures the system on reviewed test cases:

powershell
python rag/evaluation/run_baseline.py retrieval
python rag/evaluation/run_baseline.py extraction
python rag/evaluation/run_baseline.py questions
python rag/evaluation/run_baseline.py weights

Results are saved with a timestamp in rag/evaluation/results/. The test sets are small (55 retrieval cases, 38 extraction cases, 40 questions), so the numbers show direction and are not final proof.

Design rules
The knowledge base explains what an attribute means. It is never evidence about the person.
Missing or ambiguous information is never confirmed evidence.
Behavioural evidence is kept separate from the ML prediction.
Negative thinking alone is not neuroticism; one normal bad event is not a pattern.
Every known value needs the person's own words as support.
Known, unknown and uncertain stay separate states.
Known limitations
Retrieval misses some everyday wordings (for example "Tiny things set me off").
There are no knowledge files yet for stress vulnerability and negative self-evaluation.
The safety flow and the support contact details must be reviewed by a supervisor or professional before real participants use the chatbot.
Each user reply uses about three Gemini calls. A busy Gemini is retried twice before a reviewed fallback is used.
Conversations are held in memory and are not cleaned up automatically.