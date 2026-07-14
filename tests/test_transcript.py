# tests/test_transcript.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from input.transcript_parser import TranscriptParser

parser = TranscriptParser(
    interviewer_label="INTERVIEWER",
    subject_label="SUBJECT"
)

transcript = parser.parse_file("transcripts/sample_interview.txt")

# ── Test 1: structure ─────────────────────────────────────────
print("=" * 60)
print("TEST 1: Transcript structure")
print("=" * 60)
transcript.summary()

# ── Test 2: individual turns ──────────────────────────────────
print("\n" + "=" * 60)
print("TEST 2: Individual turn inspection")
print("=" * 60)

for turn in transcript.turns:
    print(f"\nTurn {turn.turn_index + 1}")
    print(f"  Q ({len(turn.question.split()):>2} words): {turn.question}")
    print(f"  A ({turn.word_count:>2} words): {turn.response[:80]}...")
    print(f"  Sentences in response: {turn.sentence_count}")

# ── Test 3: edge cases ────────────────────────────────────────
print("\n" + "=" * 60)
print("TEST 3: Edge case — custom labels")
print("=" * 60)

custom_text = """
DETECTIVE: Where were you that night?
SUSPECT: I was at home alone. Nobody can confirm that.

DETECTIVE: Did you know the victim?
SUSPECT: Not really. I may have seen him around once or twice.
"""

custom_transcript = parser.parse_text(
    custom_text.replace("DETECTIVE", "INTERVIEWER")
               .replace("SUSPECT", "SUBJECT")
)
print(f"Parsed {custom_transcript.total_turns} turns from custom text")
for t in custom_transcript.turns:
    print(f"  Turn {t.turn_index + 1}: Q='{t.question[:40]}' A='{t.response[:40]}'")