# tests/test_day3_temporal.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from input.transcript_parser import TranscriptParser
from features.nlp_features import (
    LinguisticFeatureExtractor, RoBERTaExtractor, TopicDriftDetector
)
from core.behavioral_features import BehavioralFeatureExtractor
from core.temporal_tracker import (
    TemporalSignalTracker, build_turn_signals
)

# ── Load and parse ────────────────────────────────────────────
parser     = TranscriptParser()
transcript = parser.parse_file("transcripts/sample_interview.txt")

# ── Extract all features ──────────────────────────────────────
ling_extractor = LinguisticFeatureExtractor()
roberta        = RoBERTaExtractor()
drift          = TopicDriftDetector(roberta_extractor=roberta)
behavior       = BehavioralFeatureExtractor(drift_detector=drift)
tracker        = TemporalSignalTracker(spike_threshold=0.15)

ling_features = [
    ling_extractor.extract(t.response)
    for t in transcript.turns
]
behavioral_features = behavior.extract_all(transcript.turns)

# ── Build unified turn signals ────────────────────────────────
turn_signals = build_turn_signals(
    transcript.turns,
    ling_features,
    behavioral_features
)

# ── Run temporal analysis ─────────────────────────────────────
analysis = tracker.analyze(turn_signals)

# ── Print full timeline ───────────────────────────────────────
print("=" * 75)
print("DECEPTION SIGNAL TIMELINE")
print("=" * 75)
print(f"{'Turn':<6}{'Q-Type':<13}{'Risk':>7}"
      f"{'Deception':>11}{'CogLoad':>9}{'Evasion':>9}{'Manip':>8}")
print("-" * 75)

baseline = analysis.baseline
for ts in analysis.turn_signals:
    # mark turns that are above baseline with an arrow
    risk_flag = " ▲" if ts.deception_risk > baseline["deception_risk"] + 0.10 else "  "
    print(
        f"{ts.turn_index + 1:<6}"
        f"{ts.question_type:<13}"
        f"{ts.deception_risk:>6.3f}{risk_flag}"
        f"{ts.deception_score:>11.3f}"
        f"{ts.cognitive_load:>9.3f}"
        f"{ts.evasion_score:>9.3f}"
        f"{ts.manipulation_score:>8.3f}"
    )

print("-" * 75)
print(f"{'BASELINE':<19}"
      f"{baseline['deception_risk']:>6.3f}  "
      f"{baseline['deception_score']:>11.3f}"
      f"{baseline['cognitive_load']:>9.3f}"
      f"{baseline['evasion_score']:>9.3f}"
      f"{baseline['manipulation_score']:>8.3f}")

# ── Print trends ──────────────────────────────────────────────
print("\n" + "=" * 75)
print("SIGNAL TRENDS")
print("=" * 75)
for sig, trend in analysis.trends.items():
    spike_turns = analysis.spikes.get(sig, [])
    spike_str = (
        f"  spikes at turns: {[t+1 for t in spike_turns]}"
        if spike_turns else ""
    )
    print(f"  {sig:<25} {trend.value:<12}{spike_str}")

# ── Print flagged turns ───────────────────────────────────────
print("\n" + "=" * 75)
print("FLAGGED TURNS (significant deviation from baseline)")
print("=" * 75)
any_flagged = False
for ts in analysis.turn_signals:
    if ts.flags:
        any_flagged = True
        turn = transcript.turns[ts.turn_index]
        print(f"\n  Turn {ts.turn_index + 1} "
              f"[{ts.question_type}] "
              f"pressure={ts.question_pressure:.2f}")
        print(f"  Q: {turn.question[:65]}")
        for flag in ts.flags:
            print(f"    → {flag}")

if not any_flagged:
    print("  No significant spikes detected above baseline.")

# ── Trajectory summary ────────────────────────────────────────
print("\n" + "=" * 75)
print("BEHAVIORAL TRAJECTORY SUMMARY")
print("=" * 75)
print(f"  Overall risk score : {analysis.overall_risk:.3f}")
print(f"  Trajectory         : {analysis.trajectory}")