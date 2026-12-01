# RAG-Based Adaptive Neuroticism Assessment

An adaptive, Retrieval-Augmented Generation (RAG) system developed as part of an academic Final Year Project. The system uses research-based behavioural knowledge, semantic retrieval, and LLM-assisted conversation to gather behavioural evidence related to neuroticism.

## Overview

This repository contains the RAG-based assessment component of the AI Behavioural Analysis Platform.

Instead of relying on a fixed questionnaire, the system dynamically selects follow-up questions according to the user's responses and the behavioural evidence collected during the conversation.

The system combines:

- A behavioural knowledge base
- Semantic passage retrieval
- Adaptive assessment control
- Behavioural evidence extraction
- LLM-assisted question generation
- Evidence tracking and assessment state management

**Note:** This project is intended for academic and research purposes. It is not a clinical diagnostic system.

## Main Components

### 1. Knowledge Base

The knowledge base contains research-oriented documents describing behavioural constructs relevant to neuroticism, including:

- Worry and future-oriented threat
- Rumination
- Repetitive negative thinking
- Emotional reactivity
- Social evaluation
- Related behavioural constructs

### 2. Semantic Retrieval

The retrieval component:

- Loads documents from the local knowledge base.
- Splits documents into smaller passages.
- Encodes passages using the MPNet sentence-transformer model.
- Retrieves relevant passages according to semantic similarity.
- Supplies retrieved knowledge to the assessment and question-generation process.

### 3. Adaptive Assessment

The assessment component manages:

- Assessment state
- Behavioural constructs
- Evidence collection
- Assessment objectives
- Missing evidence identification
- Adaptive follow-up selection

Questions are selected according to the information already collected rather than following a completely fixed sequence.

### 4. LLM-Based Processing

The LLM components support:

- Behavioural evidence extraction
- Identification of known and uncertain evidence
- Clarification of ambiguous responses
- Context-aware question generation
- Rejection of repetitive or misaligned questions

Gemini API integration is used for LLM-assisted processing.

## Project Structure

```text
RAG-Neuroticism/
│
├── rag/
│   ├── assessment/
│   │   ├── adaptive_controller.py
│   │   ├── assessment_state.py
│   │   └── evidence_extractor.py
│   │
│   ├── behavioral_schema/
│   │   ├── behavioral_evidence_schema.json
│   │   └── behavioral_evidence_schema.md
│   │
│   ├── knowledge_base/
│   │   └── Behavioural knowledge documents
│   │
│   ├── llm/
│   │   ├── llm_evidence_extractor.py
│   │   └── llm_question_generator.py
│   │
│   ├── retrieval/
│   │   ├── knowledge_retriever.py
│   │   ├── passage_retriever.py
│   │   └── semantic_retriever.py
│   │
│   ├── sources/
│   │   └── sources.json
│   │
│   └── tests/
│       └── RAG and adaptive assessment tests
│
├── neuroticism_module/
│   └── mpnet_embedder/
│       └── mp