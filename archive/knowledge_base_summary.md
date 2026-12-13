# Knowledge Base Summary

Short summaries of the ten knowledge-base documents and the behavioural evidence schema used by the adaptive neuroticism assessment chatbot.

---

## emotional_reactivity.md

1. Emotional reactivity describes how a person responds to emotionally meaningful events through sensitivity, intensity, persistence, and recovery.

2. The chatbot identifies triggers, emotional responses, controllability, functional impact, and repeated patterns using the user's own descriptions.

3. RAG provides research-based knowledge to help the adaptive controller identify missing evidence and generate relevant follow-up questions instead of fixed questions.

4. Emotional reactivity contributes to neuroticism-related behavioural evidence but is not a diagnosis or a direct measure of neuroticism.

---

## neuroticism_behavioral_constructs.md

1. The document defines six IPIP Neuroticism facets: Anxiety, Anger, Depression, Self-Consciousness, Immoderation, and Vulnerability as behavioural evidence categories.

2. The chatbot examines patterns such as frequency, intensity, duration, persistence, controllability, triggers, recovery, and functional impact.

3. The adaptive controller identifies missing evidence, RAG retrieves relevant scientific knowledge, and the LLM generates context-aware follow-up questions rather than following a fixed sequence.

4. The ML model predicts neuroticism, while the behavioural assessment collects supporting evidence; the system describes personality-related patterns without making clinical diagnoses.

---

## neuroticism_overview.md

1. Neuroticism is a Big Five personality trait representing individual differences in emotional stability and the tendency to experience negative emotions.

2. Its relevant behavioural constructs include anxiety, anger, depression-related affect, self-consciousness, vulnerability, and emotional stability.

3. The adaptive chatbot explores behavioural patterns through frequency, intensity, duration, persistence, controllability, triggers, and functional impact.

4. RAG retrieves relevant scientific knowledge to help the controller identify missing evidence and generate adaptive follow-up questions, while the ML model independently predicts neuroticism without clinical diagnosis.

---

## neuroticism_repetitive_thought.md

1. The document explains the relationship between neuroticism and repetitive thought, highlighting two key dimensions: exposure (frequency of repetitive thinking) and affective reactivity (emotional response to repetitive thoughts).

2. It identifies behavioural evidence such as worry, rumination, persistence, controllability, switching difficulty, and functional impact.

3. The adaptive chatbot identifies missing evidence, retrieves relevant scientific knowledge through RAG, and generates context-aware follow-up questions dynamically.

4. Research (SRC005) indicates that neuroticism is associated with greater exposure to and greater emotional reactivity toward repetitive thought, but these associations do not establish causation or diagnose a disorder.

---

## repetitive_negative_thinking.md

1. Repetitive Negative Thinking (RNT) is a cognitive pattern involving repeated, negatively focused thoughts, mainly expressed through worry and rumination.

2. The document identifies key behavioural attributes, including repetition, negative content, persistence, controllability, switching difficulty, and functional impact.

3. The adaptive chatbot identifies existing and missing evidence, retrieves relevant scientific knowledge through RAG, and generates context-aware follow-up questions dynamically.

4. Research (SRC004) explains the shared characteristics of worry and rumination, emphasising that RNT is relevant to neuroticism assessment but does not independently prove high neuroticism or indicate a clinical disorder.

---

## rumination.md

1. Rumination is a multifaceted form of repetitive thinking involving repeatedly revisiting negative experiences, mistakes, emotions, or their causes and consequences.

2. The document identifies key behavioural attributes, including triggers, repetition, frequency, persistence, intrusiveness, controllability, emotional impact, and functional impact.

3. The adaptive chatbot identifies existing and missing evidence, retrieves relevant scientific knowledge through RAG, and generates context-aware follow-up questions dynamically.

4. Research (SRC003) highlights different forms of rumination, including post-event rumination and self-evaluative thinking, which may contribute to neuroticism-related behavioural assessment but do not independently establish a diagnosis.

---

## social_evaluation.md

1. Social evaluation refers to concerns about how others judge, accept, criticise, or perceive an individual, making it a relevant behavioural construct for neuroticism assessment.

2. The document identifies key patterns such as negative social expectations, perceived judgment, criticism sensitivity, social avoidance, emotional reactivity, and post-event rumination.

3. The adaptive chatbot identifies known and missing evidence, uses RAG to retrieve relevant scientific knowledge, and generates context-aware follow-up questions dynamically.

4. Research (SRC006) indicates associations between neuroticism and responses to social judgment and feedback, but social-evaluation-related behaviour alone does not establish high neuroticism or a clinical diagnosis.

---

## stress_vulnerability.md

1. Stress vulnerability describes the tendency to be more strongly affected by stressful events than the situation would suggest, through negative bias in attention and interpretation, stronger reactions, and ineffective coping.

2. The document identifies key behavioural attributes, including triggers (especially unpredictable or uncontrollable situations), reactions that are out of proportion, coping difficulty, perceived coping, persistence, and recovery after stress.

3. The adaptive chatbot identifies existing and missing evidence, retrieves relevant scientific knowledge through RAG, and generates context-aware follow-up questions dynamically, treating the person's own description of how stress feels as the evidence rather than assuming a reaction.

4. Research (Ormel et al., 2013; Barlow et al., 2014; Bibbey et al., 2013) links neuroticism with greater impact of stress, reduced coping and slower recovery, but ordinary stress in a demanding period is normal, and stress vulnerability is a repeated pattern to look for, not a conclusion drawn from one stressful event or a clinical diagnosis.

---

## negative_self_evaluation.md

1. Negative self-evaluation refers to judging one's own actions, thoughts, or self in a harsh and negative way, often together with feelings of worthlessness, inadequacy, shame, or guilt.

2. The document identifies key behavioural attributes, including self-criticism, self-scrutiny, negative self-talk, self-doubt, and perceived inadequacy, and stresses that tone, harshness, and repetition matter more than a single self-critical remark.

3. The adaptive chatbot identifies existing and missing evidence, retrieves relevant scientific knowledge through RAG, and generates context-aware follow-up questions dynamically, distinguishing mild, practical self-reflection from harsh, global self-judgement.

4. Research (Zaccari et al., 2024; Muris and Otgaar, 2023; Judge and Bono, 2001) links self-criticism with low self-esteem, self-critical rumination, and core self-evaluations that include emotional stability, but negative self-evaluation does not independently establish high neuroticism or a clinical diagnosis.

---

## worry_future_threat.md

1. Worry involves repetitive, future-oriented negative thinking about possible threats, uncertain outcomes, and feared consequences.

2. The document identifies key assessment attributes, including repetition, persistence, controllability, switching difficulty, perceived likelihood, perceived severity, coping ability, and functional impact.

3. The adaptive chatbot identifies missing behavioural evidence, retrieves relevant scientific knowledge through RAG, and generates personalised follow-up questions dynamically rather than following a fixed question sequence.

4. The system uses worry-related patterns as supporting evidence for neuroticism assessment, while keeping behavioural assessment separate from ML-based prediction and clinical diagnosis.

---

## rag/behavioral_schema/behavioral_evidence_schema.md

1. The Behavioral Evidence Schema defines seven engineered behavioural constructs: repetitive negative thinking, worry, rumination, emotional reactivity, social evaluation, stress vulnerability, and negative self-evaluation.

2. Each construct uses observable evidence attributes with three states: known, unknown, and uncertain; missing or ambiguous information must never be treated as confirmed evidence.

3. The schema separates behavioural evidence, the existing ML neuroticism prediction, assessment state, adaptive controller, RAG retrieval, and LLM question generation, ensuring that no single behaviour is treated as proof of neuroticism.

4. The adaptive chatbot identifies missing evidence, retrieves relevant scientific knowledge, and generates one targeted follow-up question dynamically rather than using a fixed questionnaire; the schema serves as the implementation contract for the system.