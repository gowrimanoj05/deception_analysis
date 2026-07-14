# tests/test_day2_upgrades.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from input.transcript_parser import TranscriptParser
from core.conversation_memory import ConversationMemory
from core.contradiction_detector import ContradictionDetector
from core.timeline_analyzer import TimelineAnalyzer

parser     = TranscriptParser()
transcript = parser.parse_file("transcripts/sample_interview.txt")
memory     = ConversationMemory()

# simulate risk scores (use uniform for now)
turn_risks = [0.3] * len(transcript.turns)

# update memory for all turns first
for turn, risk in zip(transcript.turns, turn_risks):
    memory.update(turn, risk)

# ── Test 1: Contradiction detection ──────────────────────────
print("=" * 60)
print("TEST 1: Contradiction detection")
print("=" * 60)

detector = ContradictionDetector(memory)
c_analysis = detector.analyze(transcript.turns, turn_risks)

print(f"\nContradictions found: {len(c_analysis.contradictions)}")
for c in c_analysis.contradictions:
    print(f"\n  Type     : {c.contradiction_type}")
    print(f"  Turns    : {c.turn_a+1} vs {c.turn_b+1}")
    print(f"  Topic    : {c.topic}")
    print(f"  Severity : {c.severity:.2f}")
    print(f"  Explain  : {c.explanation}")

print(f"\nEvidence pressure events: "
      f"{len(c_analysis.evidence_pressure_events)}")
for e in c_analysis.evidence_pressure_events:
    print(f"\n  Turn       : {e.evidence_turn+1}")
    print(f"  Type       : {e.evidence_type}")
    print(f"  Pre risk   : {e.pre_risk:.3f}")
    print(f"  Post risk  : {e.post_risk:.3f}")
    print(f"  Change     : {e.behavior_change:+.3f}")
    print(f"  Flagged    : {e.flagged}")

print(f"\nRisk boost from contradictions: "
      f"{c_analysis.contradiction_risk_boost:.3f}")
print(f"Summary: {c_analysis.contradiction_summary}")

# ── Test 2: Timeline analysis ─────────────────────────────────
print("\n" + "=" * 60)
print("TEST 2: Timeline analysis")
print("=" * 60)

timeline = TimelineAnalyzer()
t_analysis = timeline.analyze(transcript.turns)

print(f"\nEvents extracted   : {len(t_analysis.events)}")
print(f"Inconsistencies    : {len(t_analysis.inconsistencies)}")
print(f"Vagueness score    : {t_analysis.vagueness_score:.3f}")
print(f"Risk boost         : {t_analysis.timeline_risk_boost:.3f}")
print(f"Has clear timeline : {t_analysis.has_clear_timeline}")

if t_analysis.events:
    print("\nExtracted events:")
    for ev in t_analysis.events:
        print(f"  Turn {ev.turn_index+1}: "
              f"time='{ev.time_reference}' "
              f"loc='{ev.location}' "
              f"action='{ev.action}'")

if t_analysis.inconsistencies:
    print("\nInconsistencies:")
    for inc in t_analysis.inconsistencies:
        print(f"  Turns {inc.turn_a+1} vs {inc.turn_b+1}: "
              f"{inc.explanation}")

print(f"\nSummary: {t_analysis.timeline_summary}")