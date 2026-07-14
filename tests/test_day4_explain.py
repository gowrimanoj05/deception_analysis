# tests/test_day4_explain.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from input.transcript_parser import TranscriptParser
from features.nlp_features import (
    LinguisticFeatureExtractor, RoBERTaExtractor, TopicDriftDetector
)
from core.behavioral_features import BehavioralFeatureExtractor
from core.temporal_tracker import TemporalSignalTracker, build_turn_signals
from core.explainability import ExplainabilityEngine

# ── Setup ─────────────────────────────────────────────────────
parser         = TranscriptParser()
transcript     = parser.parse_file("transcripts/sample_interview.txt")
ling_extractor = LinguisticFeatureExtractor()
roberta        = RoBERTaExtractor()
drift          = TopicDriftDetector(roberta_extractor=roberta)
behavior       = BehavioralFeatureExtractor(drift_detector=drift)
tracker        = TemporalSignalTracker(spike_threshold=0.15)
explainer      = ExplainabilityEngine()

# ── Extract features ──────────────────────────────────────────
ling_features      = [ling_extractor.extract(t.response)
                      for t in transcript.turns]
behavioral_features = behavior.extract_all(transcript.turns)
turn_signals        = build_turn_signals(
    transcript.turns, ling_features, behavioral_features
)
analysis = tracker.analyze(turn_signals)

# ── Generate explanation ──────────────────────────────────────
explanation = explainer.explain_conversation(
    transcript_turns=transcript.turns,
    ling_features_list=ling_features,
    behavioral_features_list=behavioral_features,
    temporal_analysis=analysis
)

# ── Print output ──────────────────────────────────────────────
print("=" * 70)
print("DECEPTION ANALYSIS REPORT")
print("=" * 70)
print(f"Overall Risk  : {explanation.overall_risk:.3f} "
      f"[{explanation.risk_level}]")
print()

print("KEY FINDINGS:")
print("-" * 70)
for finding in explanation.key_findings:
    print(f"  • {finding}")

print()
print("QUESTION TYPE ANALYSIS:")
print("-" * 70)
for qtype, info in explanation.question_type_analysis.items():
    print(f"  {qtype:<15} avg_risk={info['avg_risk']:.3f} "
          f"[{info['risk_level']}]  "
          f"({info['turn_count']} turn(s))")

print()
print("PER-TURN EXPLANATIONS:")
print("=" * 70)
for exp in explanation.turn_explanations:
    print(f"\nTurn {exp.turn_index + 1} [{exp.question_type}] "
          f"— {exp.risk_level} (risk={exp.deception_risk:.3f})")
    print(f"  Q: {exp.question[:65]}")
    print(f"  Narrative: {exp.narrative}")
    if exp.behavioral_flags:
        print(f"  Flags:")
        for flag in exp.behavioral_flags[:4]:
            print(f"    → {flag}")
    print(f"  Top signals: " + ", ".join(
        f"{s['signal']}={s['value']:.2f}" for s in exp.top_signals
    ))

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(explanation.narrative_summary)

print()
print("ALL BEHAVIORAL FLAGS DETECTED:")
print("-" * 70)
for flag in explanation.behavioral_flags:
    print(f"  → {flag}")