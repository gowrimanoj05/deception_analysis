# tests/test_day2_behavioral.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from input.transcript_parser import TranscriptParser
from features.nlp_features import RoBERTaExtractor, TopicDriftDetector
from core.behavioral_features import BehavioralFeatureExtractor

# load transcript
parser = TranscriptParser()
transcript = parser.parse_file("transcripts/sample_interview.txt")

# initialize extractors
roberta  = RoBERTaExtractor()
drift    = TopicDriftDetector(roberta_extractor=roberta)
behavior = BehavioralFeatureExtractor(drift_detector=drift)

# extract behavioral features for all turns
behavioral_features = behavior.extract_all(transcript.turns)

# ── Print results ─────────────────────────────────────────────
print("=" * 75)
print(f"{'Turn':<6} {'Q-Type':<12} {'Pressure':>9} {'Evasion':>9} "
      f"{'Manip':>9} {'Drift':>8} {'Direct':>8} {'Ans?':>6}")
print("=" * 75)

for bf in behavioral_features:
    print(
        f"{bf.turn_index + 1:<6}"
        f"{bf.question_type:<12}"
        f"{bf.question_pressure:>9.2f}"
        f"{bf.evasion_score:>9.3f}"
        f"{bf.manipulation_score:>9.3f}"
        f"{bf.topic_drift_score:>8.3f}"
        f"{bf.directness_score:>8.3f}"
        f"{'YES' if bf.answer_given else 'NO':>6}"
    )

print("=" * 75)

# ── Flag suspicious turns ─────────────────────────────────────
print("\nFLAGGED TURNS (evasion > 0.3 OR manipulation > 0.3):")
print("-" * 55)
for bf in behavioral_features:
    flags = []
    if bf.evasion_score > 0.3:
        flags.append(f"evasion={bf.evasion_score:.3f}")
    if bf.manipulation_score > 0.3:
        flags.append(f"manipulation={bf.manipulation_score:.3f}")
    if not bf.answer_given:
        flags.append("NO DIRECT ANSWER")
    if flags:
        turn = transcript.turns[bf.turn_index]
        print(f"\n  Turn {bf.turn_index + 1} [{bf.question_type}]")
        print(f"  Q: {turn.question[:65]}")
        print(f"  Flags: {', '.join(flags)}")