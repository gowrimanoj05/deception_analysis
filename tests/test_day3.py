# tests/test_day3.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from features.nlp_features import (
    LinguisticFeatureExtractor,
    RoBERTaExtractor,
    TopicDriftDetector
)

# single shared RoBERTa instance
roberta  = RoBERTaExtractor()
detector = TopicDriftDetector(roberta_extractor=roberta)
ling     = LinguisticFeatureExtractor()

# ── Test 1: embedding shape ───────────────────────────────────
print("=" * 55)
print("TEST 1: Embedding shape")
print("=" * 55)
embedding = roberta.get_embedding("I was at home that evening.")
print(f"Shape      : {embedding.shape}")   # expect (768,)
print(f"First 5    : {embedding[:5].round(3)}")

# ── Test 2: topic drift ───────────────────────────────────────
print("\n" + "=" * 55)
print("TEST 2: Topic drift detection")
print("=" * 55)

turns = [
    {
        'question': "Where were you on Friday night?",
        'response': "I was at home watching TV with my family."
    },
    {
        'question': "Where were you on Friday night?",
        'response': "You always question everything I do. This is unfair."
    },
    {
        'question': "Did you approve the payment?",
        'response': "Yes, I approved it on Tuesday afternoon."
    },
    {
        'question': "Did you approve the payment?",
        'response': "There are many approval procedures that exist in organizations."
    },
    {
        'question': "Do you know the suspect?",
        'response': "Why are you asking me? Everyone gets questioned like this."
    }
]

results = detector.analyze_conversation(turns)
for r in results:
    print(f"  [{r['flag']:<8}] drift={r['drift_score']:.3f}")
    print(f"    Q: {r['question']}")
    print(f"    A: {r['response'][:60]}")
    print()

# ── Test 3: combined lexicon + drift ─────────────────────────
print("=" * 55)
print("TEST 3: Combined lexicon + topic drift")
print("=" * 55)
print(f"{'RESPONSE':<12} {'lex_deception':>14} {'cog_load':>9} {'drift':>7}")
print("-" * 45)

combined_tests = [
    ("honest",
     "Where were you?",
     "I was at home at 6pm. I cooked dinner."),

    ("evasive",
     "Did you take the money?",
     "I don't know why you'd think that. I never do anything wrong."),

    ("deflecting",
     "Did you approve the transfer?",
     "You always blame me. This is completely unfair to me."),

    ("over-explain",
     "Did you sign the document?",
     "I sign many documents because my role requires it and I always "
     "follow every procedure correctly as required by compliance rules.")
]

for label, question, response in combined_tests:
    f     = ling.extract(response)
    drift = detector.topic_drift_score(question, response)
    print(
        f"  {label:<12}"
        f"{f.deception_score:>14.3f}"
        f"{f.cognitive_load_score:>9.3f}"
        f"{drift:>7.3f}"
    )